from diffusers import StableDiffusionPipeline 
import torch 
 
pipe = StableDiffusionPipeline.from_pretrained("runwayml/stable-diffusion-v1-5", torch_dtype=torch.float32) 
pipe = pipe.to("cpu") 
prompt = input("Enter your prompt: ") 
image = pipe(prompt).images[0] 
image.save("result.png") 
print("? Image saved as result.png") 
