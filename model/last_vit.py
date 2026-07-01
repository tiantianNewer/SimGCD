# -*- coding: utf-8 -*-
import torch
import torch.nn as nn
import torch.nn.functional as F

class Add_LASTViT(nn.Module):
	def __init__(self, backbone, image_size=224, patch_size=16, hidden_dim=768, num_classes: int = 1000, baseline=False, return_patch_scores_distribution=False):
		super().__init__()
		self.num_classes = num_classes
		self.image_size = image_size
		self.patch_size = patch_size
		self.hidden_dim = hidden_dim
		# dino-v1:num_layers=12, num_heads=12, mlp_dim=3072, num_classes=0
		self.cached_kernel = None

		self.backbone = backbone
		self.backbone.cls_token = nn.Parameter(torch.zeros(1, 1, hidden_dim))
		self.backbone.heads = nn.Linear(hidden_dim, num_classes)
		'''
		# dino-v1 model project to LAST-ViT
		self.conv_proj = backbone.patch_embed.proj
		self.blocks = backbone.blocks
		self.norm = backbone.norm
		self.heads = None
		'''
		self.baseline = baseline
		self.return_patch_scores_distribution = return_patch_scores_distribution

	def _process_input(self, x: torch.Tensor) -> torch.Tensor:
		n, c, h, w = x.shape
		p = self.patch_size
		torch._assert(h == self.image_size, f"Wrong image height! Expected {self.image_size} but got {h}!")
		torch._assert(w == self.image_size, f"Wrong image width! Expected {self.image_size} but got {w}!")
		n_h = h // p
		n_w = w // p

		# (n, c, h, w) -> (n, hidden_dim, n_h, n_w)
		x = self.backbone.patch_embed.proj(x)
		# (n, hidden_dim, n_h, n_w) -> (n, hidden_dim, (n_h * n_w))
		x = x.reshape(n, self.hidden_dim, n_h * n_w)

		# (n, hidden_dim, (n_h * n_w)) -> (n, (n_h * n_w), hidden_dim)
		# The self attention layer expects inputs in the format (N, S, E)
		# where S is the source sequence length, N is the batch size, E is the
		# embedding dimension
		x = x.permute(0, 2, 1)

		return x
	
	@staticmethod
	def gaussian_kernel_1d(kernel_size, sigma):
		kernel = torch.exp(-0.5 * (torch.arange(-kernel_size // 2 + 1, kernel_size // 2 + 1).float() / sigma) ** 2)
		kernel = kernel / torch.max(kernel)
		return kernel

	def low_pass_filter(self, patch_tokens: torch.Tensor, guassian_kernel: torch.Tensor) -> torch.Tensor:
		"""Apply the frequency-domain low-pass filter from LAST-ViT."""
		original_dtype = patch_tokens.dtype
		if patch_tokens.dtype in {torch.float16, torch.bfloat16}:
			patch_tokens = patch_tokens.float()
		spectrum = torch.fft.fft(patch_tokens, dim=-1)
		spectrum = torch.fft.fftshift(spectrum, dim=-1)
		spectrum = spectrum * guassian_kernel
		spectrum = torch.fft.ifftshift(spectrum, dim=-1)
		filtered = torch.fft.ifft(spectrum, dim=-1).real
		return filtered.to(dtype=original_dtype)

	def forward(self, x: torch.Tensor):
		# 兼容DINO/torchvision输入: [B, C, H, W]
		x = self._process_input(x)
		n = x.shape[0]
		# Expand the class token to the full batch
		batch_cls_token = self.backbone.cls_token.expand(n, -1, -1)
		x = torch.cat([batch_cls_token, x], dim=1)
		# x = self.encoder(x)
		for block in self.backbone.blocks:
			x = block(x)
		x = self.backbone.norm(x)

		# LazyStrike Token Selection
		if self.cached_kernel is None:
			self.cached_kernel = self.gaussian_kernel_1d(x.shape[-1], x.shape[-1] ** 0.5).to(x.device).unsqueeze(0).unsqueeze(0)
		
		x_detach = x[:, 1:]
		low_pass_tokens = self.low_pass_filter(x_detach, self.cached_kernel)
		diff = x_detach / torch.abs(low_pass_tokens - x_detach + 1e-6)
		_, indices = torch.topk(diff, k=1, dim=1, largest=True)
		sel_p = torch.gather(x_detach, 1, indices)
		cls_token = torch.mean(sel_p, dim=1)
		if self.baseline:
			cls_token = x[:, 0]
		
		if self.return_patch_scores_distribution:
			return_dict = {"patch_tokens": x_detach, "selected_indices": indices, "cls_token_token": cls_token}
			return_dict["logits"] = self.backbone.heads(cls_token)
			return_dict["patch_scores"] = F.cosine_similarity(
				x_detach,
				cls_token.unsqueeze(1).expand_as(x_detach),
				dim=-1,
			)
			return_dict["vote_counts"] = self._vote_counts(indices, x_detach.shape[1]) # 每个patch被hidden_dim个通道选中的次数
			return return_dict
		else:
			return cls_token
	
	def _vote_counts(self, selected_indices: torch.Tensor, num_patches: int) -> torch.Tensor:
		"""Count how often each patch is selected across feature channels."""
		batch_size, topk, num_channels = selected_indices.shape
		flat_indices = selected_indices.permute(0, 2, 1).reshape(batch_size, num_channels * topk)
		votes = torch.zeros(
			batch_size,
			num_patches,
			device=selected_indices.device,
			dtype=torch.long,
		)
		ones = torch.ones_like(flat_indices, dtype=votes.dtype)
		votes.scatter_add_(1, flat_indices, ones)
		return votes

if __name__ == "__main__":
	# Test the Add_LASTViT module
	model = torch.hub.load('facebookresearch/dino:main', 'dino_vitb16')
	last_vit_model = Add_LASTViT(model, image_size=224, hidden_dim=768, num_classes=1000)
	input_tensor = torch.randn(2, 3, 224, 224)  # Batch of 2 images
	output1 = model(input_tensor)
	print(output1.shape)  # Should print torch.Size([2, 768])
	output2 = last_vit_model(input_tensor)
	print(output2.shape)  # Should print torch.Size([2, 768]) if baseline is False