import os, json, math, random
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torch.utils.tensorboard import SummaryWriter
from tqdm.auto import tqdm
from transformers import CLIPTextModel, CLIPTokenizer
from diffusers import AutoencoderKL, UNet2DConditionModel, DDPMScheduler, StableDiffusionPipeline
from diffusers.training_utils import cast_training_params
from diffusers.utils import convert_state_dict_to_diffusers
from peft import LoraConfig
from peft.utils import get_peft_model_state_dict

# ---------- settings ----------
MODEL = "stable-diffusion-v1-5/stable-diffusion-v1-5"
DATA = "/kaggle/working/flowers_full"
OUT = "/kaggle/working/lora_flowers_v3"
STEPS, BS, ACC = 1500, 2, 2
LR_UNET, LR_TE = 1e-4, 5e-5
RANK, SEED = 16, 42
dev = "cuda"
torch.manual_seed(SEED); random.seed(SEED)
os.makedirs(OUT, exist_ok=True)

# ---------- model ----------
tok = CLIPTokenizer.from_pretrained(MODEL, subfolder="tokenizer")
te = CLIPTextModel.from_pretrained(MODEL, subfolder="text_encoder")
vae = AutoencoderKL.from_pretrained(MODEL, subfolder="vae")
unet = UNet2DConditionModel.from_pretrained(MODEL, subfolder="unet")
noise_sched = DDPMScheduler.from_pretrained(MODEL, subfolder="scheduler")

for m in (te, vae, unet):
    m.requires_grad_(False)
    m.to(dev, dtype=torch.float16)

# LoRA on the U-Net attention layers AND on the CLIP text encoder
unet.add_adapter(LoraConfig(r=RANK, lora_alpha=RANK, init_lora_weights="gaussian",
                            target_modules=["to_k", "to_q", "to_v", "to_out.0"]))
te.add_adapter(LoraConfig(r=RANK, lora_alpha=RANK, init_lora_weights="gaussian",
                          target_modules=["q_proj", "k_proj", "v_proj", "out_proj"]))
cast_training_params([unet, te], dtype=torch.float32)  # trainable LoRA weights in fp32
unet.enable_gradient_checkpointing()

unet_params = [p for p in unet.parameters() if p.requires_grad]
te_params = [p for p in te.parameters() if p.requires_grad]
print(f"trainable params  U-Net: {sum(p.numel() for p in unet_params):,}  "
      f"text encoder: {sum(p.numel() for p in te_params):,}")

# ---------- data ----------
class FlowerDS(Dataset):
    def __init__(self):
        with open(f"{DATA}/metadata.jsonl") as f:
            self.items = [json.loads(l) for l in f]
        self.tf = transforms.Compose([
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5]),  # pixels to [-1, 1]
        ])
    def __len__(self):
        return len(self.items)
    def __getitem__(self, i):
        it = self.items[i]
        img = self.tf(Image.open(f"{DATA}/{it['file_name']}").convert("RGB"))
        ids = tok(it["text"], padding="max_length", max_length=tok.model_max_length,
                  truncation=True, return_tensors="pt").input_ids[0]
        return img, ids

dl = DataLoader(FlowerDS(), batch_size=BS, shuffle=True, num_workers=2, drop_last=True)

# ---------- optimizer ----------
opt = torch.optim.AdamW([{"params": unet_params, "lr": LR_UNET},
                         {"params": te_params, "lr": LR_TE}], weight_decay=1e-2)
lr_sched = torch.optim.lr_scheduler.LambdaLR(
    opt, lambda s: 0.5 * (1 + math.cos(math.pi * min(s, STEPS) / STEPS)))
scaler = torch.amp.GradScaler("cuda")
writer = SummaryWriter(f"{OUT}/logs")

def save(path):
    os.makedirs(path, exist_ok=True)
    StableDiffusionPipeline.save_lora_weights(
        path,
        unet_lora_layers=convert_state_dict_to_diffusers(get_peft_model_state_dict(unet)),
        text_encoder_lora_layers=convert_state_dict_to_diffusers(get_peft_model_state_dict(te)),
        safe_serialization=True,
    )

# ---------- training loop ----------
step, micro, running = 0, 0, 0.0
unet.train(); te.train()
pbar = tqdm(total=STEPS, mininterval=30)
while step < STEPS:
    for img, ids in dl:
        img, ids = img.to(dev, dtype=torch.float16), ids.to(dev)
        with torch.no_grad():
            latents = vae.encode(img).latent_dist.sample() * vae.config.scaling_factor
        noise = torch.randn_like(latents)
        t = torch.randint(0, noise_sched.config.num_train_timesteps,
                          (latents.shape[0],), device=dev).long()
        noisy = noise_sched.add_noise(latents, noise, t)

        with torch.autocast("cuda", dtype=torch.float16):
            text_emb = te(ids)[0]
            pred = unet(noisy, t, text_emb).sample
        loss = F.mse_loss(pred.float(), noise.float())
        scaler.scale(loss / ACC).backward()
        running += loss.item() / ACC
        micro += 1

        if micro % ACC == 0:
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(unet_params + te_params, 1.0)
            scaler.step(opt); scaler.update()
            opt.zero_grad(set_to_none=True); lr_sched.step()
            step += 1
            writer.add_scalar("train_loss", running, step)
            pbar.update(1); pbar.set_postfix(loss=f"{running:.3f}")
            running = 0.0
            if step % 500 == 0 and step < STEPS:
                save(f"{OUT}/checkpoint-{step}")
            if step >= STEPS:
                break

save(OUT)
writer.close()
print("Saved LoRA (U-Net + text encoder) to", OUT)
