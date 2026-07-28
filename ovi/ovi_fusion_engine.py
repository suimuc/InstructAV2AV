import os
import sys
import uuid
import cv2
import glob
import torch
import logging
from textwrap import indent
import torch.nn as nn
from diffusers import FluxPipeline
from tqdm import tqdm
from ovi.distributed_comms.parallel_states import get_sequence_parallel_state, nccl_info
from ovi.utils.model_loading_utils import init_fusion_score_model_ovi, init_text_model, init_mmaudio_vae, init_wan_vae_2_2, load_fusion_checkpoint
from ovi.utils.fm_solvers_unipc import FlowUniPCMultistepScheduler
from diffusers import FlowMatchEulerDiscreteScheduler
from ovi.utils.fm_solvers import (FlowDPMSolverMultistepScheduler,
                               get_sampling_sigmas, retrieve_timesteps)
import traceback
from pathlib import Path
from omegaconf import OmegaConf
from ovi.utils.processing_utils import clean_text, preprocess_image_tensor, snap_hw_to_multiple_of_32, scale_hw_to_area_divisible
import re


DEFAULT_CONFIG_PATH = (
    Path(__file__).resolve().parent
    / "configs"
    / "inference"
    / "inference_av_edit.yaml"
)


def _load_default_config():
    if not DEFAULT_CONFIG_PATH.is_file():
        raise FileNotFoundError(
            f"Inference configuration not found: {DEFAULT_CONFIG_PATH}"
        )
    return OmegaConf.load(DEFAULT_CONFIG_PATH)


DEFAULT_CONFIG = _load_default_config()

NAME_TO_MODEL_SPECS_MAP = {
    "720x720_5s": {
        "path": "model.safetensors",
        "video_latent_length": 31,
        "audio_latent_length": 157,
        "video_area": 720 * 720,
        "formatter": lambda text: re.sub(r"Audio:\s*(.*)", r"<AUDCAP>\1<ENDAUDCAP>", text, flags=re.S)
    },
    "960x960_5s": {
        "path": "model_960x960.safetensors",
        "video_latent_length": 31,
        "audio_latent_length": 157,
        "video_area": 960 * 960,
        "formatter": lambda text: re.sub(r"<AUDCAP>(.*?)<ENDAUDCAP>", r"Audio: \1", text, flags=re.S)
    }, 
    "960x960_10s": {
        "path": "model_960x960_10s.safetensors",
        "video_latent_length": 61,
        "audio_latent_length": 314,
        "video_area": 960 * 960,
        "formatter": lambda text: re.sub(r"<AUDCAP>(.*?)<ENDAUDCAP>", r"Audio: \1", text, flags=re.S)
    }
}


class OviFusionEngine(nn.Module):
    def __init__(self, config=None, device=0, target_dtype=torch.bfloat16):
        super().__init__()
        if config is None:
            config = DEFAULT_CONFIG
        # Load fusion model
        self.device = device
        self.target_dtype = target_dtype
        meta_init = False
        self.cpu_offload = config.get("cpu_offload", False) or config.get("mode") == "t2i2v"
        if self.cpu_offload:
            logging.info("CPU offloading is enabled. Initializing all models aside from VAEs on CPU")
        av2av_edit = config.get("av2av_edit", False)
        self.av2av_edit = av2av_edit
        self.concat_edit_source_latents = config.get("concat_edit_source_latents", True)
        self.use_siga = config.get("use_siga", False)
        has_video = config.get("has_video", True)
        has_audio = config.get("has_audio", True)
        self.has_video = has_video
        self.has_audio = has_audio
        model, video_config, audio_config = init_fusion_score_model_ovi(
            rank=device,
            meta_init=meta_init,
            av2av_edit=av2av_edit,
            concat_edit_source_latents=self.concat_edit_source_latents,
            has_video=has_video,
            has_audio=has_audio,
            use_siga=self.use_siga,
        )


        fp8 = config.get("fp8", False)
        int8 = config.get("qint8", False)
        if fp8:
            assert not config.get("mode") == "t2i2v", "Image generation with FluxPipeline is not supported with fp8 quantization. This is because if you are unable to run the bf16 model, you likely cannot run image gen model"


        self.scheduler, self.timesteps = self.get_scheduler_time_steps(
            sampling_steps = 1000,
            device=self.device,
        )


        if not meta_init:
            if not fp8:
                model = model.to(dtype=target_dtype)
            model = (
                model.to(device=device if not self.cpu_offload else "cpu")
                .eval()
            )

        # Load VAEs
        if (has_video):
            vae_model_video = init_wan_vae_2_2(config.ckpt_dir, rank=device)
            vae_model_video.model.requires_grad_(False).eval()
            vae_model_video.model = vae_model_video.model.bfloat16()
            self.vae_model_video = vae_model_video
            
        if (has_audio):
            vae_model_audio = init_mmaudio_vae(config.ckpt_dir, rank=device)
            vae_model_audio.requires_grad_(False).eval()
            self.vae_model_audio = vae_model_audio.bfloat16()

        # Load T5 text model
        self.text_model = init_text_model(config.ckpt_dir, rank=device, cpu_offload=self.cpu_offload)
        if config.get("shard_text_model", False):
            raise NotImplementedError("Sharding text model is not implemented yet.")
        if self.cpu_offload:
            self.offload_to_cpu(self.text_model.model)

        # Find fusion ckpt in the same dir used by other components
        model_name = config.get("model_name", "960x960_5s")
        self.model_name = model_name
        assert model_name in NAME_TO_MODEL_SPECS_MAP, f"Model name {model_name} not found in predefined model name to path map."
        model_specs = NAME_TO_MODEL_SPECS_MAP[model_name]
        basename = model_specs["path"]
        if fp8:
            assert model_name == "720x720_5s", "FP8 quantization is only supported for 720x720_5s model currently."
            basename = "model_fp8_e4m3fn.safetensors"
        
        if config.get("finetune_path", False):
            checkpoint_path = config.get("finetune_path")
            
        else:
            checkpoint_path = os.path.join(
                config.ckpt_dir,
                "Ovi",
                basename,
            )

        if not os.path.exists(checkpoint_path):
            raise RuntimeError(f"REQUIRED fusion checkpoint not found in {config.ckpt_dir}, please download...")

        load_fusion_checkpoint(model, checkpoint_path=checkpoint_path, from_meta=meta_init)

        if meta_init:
            if not fp8:
                model = model.to(dtype=target_dtype)
            model = model.to(device=device if not self.cpu_offload else "cpu")
            model.set_rope_params(has_video = has_video, has_audio = has_audio)
        self.model = model

        ## Load t2i as part of pipeline
        self.image_model = None
        
        if config.get("mode") == "t2i2v":
            logging.info(f"Loading Flux Krea for first frame generation...")
            self.image_model = FluxPipeline.from_pretrained("black-forest-labs/FLUX.1-Krea-dev", torch_dtype=torch.bfloat16)
            self.image_model.enable_model_cpu_offload(gpu_id=self.device) #save some VRAM by offloading the model to CPU. Remove this if you have enough GPU VRAM

        # Fixed attributes, non-configurable
        if has_audio:
            self.audio_latent_channel = audio_config.get("in_dim")
            self.audio_latent_length = model_specs["audio_latent_length"]
        if has_video:
            self.video_latent_channel = video_config.get("in_dim")
            self.video_latent_length = model_specs["video_latent_length"]
        
        self.text_formatter = model_specs["formatter"]
        self.target_area = model_specs["video_area"]


        logging.info(f"OVI Fusion Engine initialized, cpu_offload={self.cpu_offload}. GPU VRAM allocated: {torch.cuda.memory_allocated(device)/1e9:.2f} GB, reserved: {torch.cuda.memory_reserved(device)/1e9:.2f} GB")

    def _should_concat_edit_source_latents(self):
        return self.av2av_edit and self.concat_edit_source_latents

    def _maybe_concat_edit_latents(self, latents, ori_latents, dim):
        if self._should_concat_edit_source_latents():
            return torch.cat([latents, ori_latents], dim=dim)
        return latents

    @torch.inference_mode()
    def generate(self,
                    text_prompt, 
                    image_path=None,
                    video_frame_height_width=None,
                    seed=100,
                    solver_name="unipc",
                    sample_steps=50,
                    shift=5.0,
                    video_guidance_scale=5.0,
                    audio_guidance_scale=4.0,
                    slg_layer=9,
                    video_negative_prompt="",
                    audio_negative_prompt="",
                    input_video=None,
                    input_audio=None,
                ):

        params = {
            "Text Prompt": text_prompt,
            "Image Path": image_path if image_path else "None (T2V mode)",
            "Frame Height Width": video_frame_height_width,
            "Seed": seed,
            "Solver": solver_name,
            "Sample Steps": sample_steps,
            "Shift": shift,
            "Video Guidance Scale": video_guidance_scale,
            "Audio Guidance Scale": audio_guidance_scale,
            "SLG Layer": slg_layer,
            "Video Negative Prompt": video_negative_prompt,
            "Audio Negative Prompt": audio_negative_prompt,
        }
        if (self.av2av_edit):
            assert input_video is not None and input_audio is not None, "The model is for av2av editing, please provide video and audio!"

        pretty = "\n".join(f"{k:>24}: {v}" for k, v in params.items())
        logging.info("\n========== Generation Parameters ==========\n"
                    f"{pretty}\n"
                    "==========================================")
        try:
            scheduler_video, timesteps_video = self.get_scheduler_time_steps(
                sampling_steps=sample_steps,
                device=self.device,
                solver_name=solver_name,
                shift=shift
            )
            scheduler_audio, timesteps_audio = self.get_scheduler_time_steps(
                sampling_steps=sample_steps,
                device=self.device,
                solver_name=solver_name,
                shift=shift
            )

            is_t2v = image_path is None
            is_i2v = not is_t2v

            first_frame = None
            image = None

            # text and image checks
            formatted_text_prompt = self.text_formatter(text_prompt)
            if formatted_text_prompt != text_prompt:
                logging.info(f"Wrong audio description format detected! Please use <AUDCAP>...<ENDAUDCAP> tags for 720x720_5s model and Audio: ... for 960x960 models.\n \
                             Original prompt: {text_prompt}\nFormatted prompt: {formatted_text_prompt}")
                text_prompt = formatted_text_prompt

            if is_i2v and not self.image_model:
                # Load first frame from path
                first_frame = preprocess_image_tensor(image_path, self.device, self.target_dtype, resize_total_area=self.target_area)
            else:
                assert video_frame_height_width is not None, f"If mode=t2v or t2i2v, video_frame_height_width must be provided."

                # input resolution should be at least 0.9x of video area of model spec
                input_area = video_frame_height_width[0] * video_frame_height_width[1]
                if input_area < 0.9 * self.target_area or input_area > 1.1 * self.target_area:
                    logging.warning(f"[Detected model: {self.model_name}] Input video frame area {input_area} is more than 10\% smaller or larger than model's target area {self.target_area}. This may lead to suboptimal results, please refer to readme for best resolutions or use the right model. DEFAULTING TO MODEL'S TARGET AREA while preserving given aspect ratio.")

                video_h, video_w = video_frame_height_width
                video_h, video_w = snap_hw_to_multiple_of_32(video_h, video_w, area = self.target_area)
                video_latent_h, video_latent_w = video_h // 16, video_w // 16
                if self.image_model is not None:
                    # this already means t2v mode with image model
                    image_h, image_w = scale_hw_to_area_divisible(video_h, video_w, area = 1024 * 1024)
                    image = self.image_model(
                        clean_text(text_prompt),
                        height=image_h,
                        width=image_w,
                        guidance_scale=4.5,
                        generator=torch.Generator().manual_seed(seed)
                    ).images[0]
                    first_frame = preprocess_image_tensor(image, self.device, self.target_dtype, resize_total_area=self.target_area)
                    is_i2v = True
                else:
                    print(f"Pure T2V mode: calculated video latent size: {video_latent_h} x {video_latent_w}")

            
            if self.cpu_offload:
                self.text_model.model = self.text_model.model.to(self.device)
            text_embeddings = self.text_model([text_prompt, video_negative_prompt, audio_negative_prompt], self.text_model.device)
            text_embeddings = [emb.to(self.target_dtype).to(self.device) for emb in text_embeddings]

            if self.cpu_offload:
                self.offload_to_cpu(self.text_model.model)

            # Split embeddings
            text_embeddings_audio_pos = text_embeddings[0]
            text_embeddings_video_pos = text_embeddings[0] 

            text_embeddings_video_neg = text_embeddings[1]
            text_embeddings_audio_neg = text_embeddings[2]

            if is_i2v:
                if self.cpu_offload:
                    self.vae_model_video.model = self.vae_model_video.model.to(
                        self.device
                    )
                with torch.no_grad():
                    latents_images = self.vae_model_video.wrapped_encode(first_frame[:, :, None]).to(self.target_dtype).squeeze(0) # c 1 h w 
                latents_images = latents_images.to(self.target_dtype)
                video_latent_h, video_latent_w = latents_images.shape[2], latents_images.shape[3]
                if self.cpu_offload:
                    self.offload_to_cpu(self.vae_model_video.model)
            # import pdb; pdb.set_trace()
            video_ori_latents = None
            audio_ori_latents = None
            if (self.av2av_edit):
                
                if self.cpu_offload:
                    self.vae_model_video.model = self.vae_model_video.model.to(
                        self.device
                    )
                    self.vae_model_audio = self.vae_model_audio.to(
                        self.device
                    )
                # import pdb; pdb.set_trace()
                with torch.no_grad():
                    video_ori_latents = self.vae_model_video.wrapped_encode(input_video).to(self.target_dtype).squeeze(0)  # c 1 h w
                    audio_ori_latents = self.vae_model_audio.wrapped_encode(input_audio).squeeze(0).transpose(0,1)
                torch.cuda.empty_cache()
                if self.cpu_offload:
                    self.offload_to_cpu(self.vae_model_video.model)
                    self.offload_to_cpu(self.vae_model_audio)
                 
                
                video_noise = torch.randn_like(video_ori_latents)   
                audio_noise = torch.randn_like(audio_ori_latents)

            else:
                video_noise = torch.randn((self.video_latent_channel, self.video_latent_length, video_latent_h, video_latent_w), device=self.device, dtype=self.target_dtype, generator=torch.Generator(device=self.device).manual_seed(seed))  # c, f, h, w
                audio_noise = torch.randn((self.audio_latent_length, self.audio_latent_channel), device=self.device, dtype=self.target_dtype, generator=torch.Generator(device=self.device).manual_seed(seed))  # 1, l c -> l, c
            
            # Calculate sequence lengths from actual latents
            max_seq_len_audio = audio_noise.shape[0]  # L dimension from latents_audios shape [1, L, D]
            _patch_size_h, _patch_size_w = self.model.video_model.patch_size[1], self.model.video_model.patch_size[2]
            max_seq_len_video = video_noise.shape[1] * video_noise.shape[2] * video_noise.shape[3] // (_patch_size_h*_patch_size_w) # f * h * w from [1, c, f, h, w]
            
            # Sampling loop
            if self.cpu_offload:
                self.offload_to_cpu(self.vae_model_video.model)
                self.offload_to_cpu(self.vae_model_audio)
                self.model = self.model.to(self.device)
            if hasattr(self.model, "reset_siga_gate_visualization"):
                self.model.reset_siga_gate_visualization()
                self.model.set_siga_gate_visualization_context(
                    step_index=None,
                    pass_name=None,
                )
            with torch.amp.autocast('cuda', enabled=self.target_dtype != torch.float32, dtype=self.target_dtype):
                for i, (t_v, t_a) in tqdm(enumerate(zip(timesteps_video, timesteps_audio))):
                    timestep_input = torch.full((1,), t_v, device=self.device)

                    if is_i2v:
                        video_noise[:, :1] = latents_images
                    video_noise_input = self._maybe_concat_edit_latents(video_noise, video_ori_latents, dim=0)
                    audio_noise_input = self._maybe_concat_edit_latents(audio_noise, audio_ori_latents, dim=1)
                        
                    # Positive (conditional) forward pass
                    if hasattr(self.model, "set_siga_gate_visualization_context"):
                        self.model.set_siga_gate_visualization_context(
                            step_index=i,
                            pass_name="pos",
                        )
                    pos_forward_args = {
                        'audio_context': [text_embeddings_audio_pos],
                        'vid_context': [text_embeddings_video_pos],
                        'vid_seq_len': max_seq_len_video,
                        'audio_seq_len': max_seq_len_audio,
                        'first_frame_is_clean': is_i2v
                    }
                    if self.av2av_edit and self.use_siga:
                        pos_forward_args.update({
                            'vid_source': [video_ori_latents],
                            'audio_source': [audio_ori_latents],
                        })

                    pred_vid_pos, pred_audio_pos = self.model(
                        vid=[video_noise_input],
                        audio=[audio_noise_input],
                        t=timestep_input,
                        **pos_forward_args
                    )
                    
                    # Negative (unconditional) forward pass  
                    if hasattr(self.model, "set_siga_gate_visualization_context"):
                        self.model.set_siga_gate_visualization_context(
                            step_index=i,
                            pass_name="neg",
                        )
                    neg_forward_args = {
                        'audio_context': [text_embeddings_audio_neg],
                        'vid_context': [text_embeddings_video_neg],
                        'vid_seq_len': max_seq_len_video,
                        'audio_seq_len': max_seq_len_audio,
                        'first_frame_is_clean': is_i2v,
                        'slg_layer': slg_layer
                    }
                    if self.av2av_edit and self.use_siga:
                        neg_forward_args.update({
                            'vid_source': [video_ori_latents],
                            'audio_source': [audio_ori_latents],
                        })
                    
                    pred_vid_neg, pred_audio_neg = self.model(
                        vid=[video_noise_input],
                        audio=[audio_noise_input],
                        t=timestep_input,
                        **neg_forward_args
                    )

                    # Apply classifier-free guidance
                    pred_video_guided = pred_vid_neg[0] + video_guidance_scale * (pred_vid_pos[0] - pred_vid_neg[0])
                    pred_audio_guided = pred_audio_neg[0] + audio_guidance_scale * (pred_audio_pos[0] - pred_audio_neg[0])

                    # Update noise using scheduler
                    video_noise = scheduler_video.step(
                        pred_video_guided.unsqueeze(0), t_v, video_noise.unsqueeze(0), return_dict=False
                    )[0].squeeze(0)

                    audio_noise = scheduler_audio.step(
                        pred_audio_guided.unsqueeze(0), t_a, audio_noise.unsqueeze(0), return_dict=False
                    )[0].squeeze(0)
                if hasattr(self.model, "set_siga_gate_visualization_context"):
                    self.model.set_siga_gate_visualization_context(
                        step_index=None,
                        pass_name=None,
                    )

                if self.cpu_offload:
                    self.offload_to_cpu(self.model)
                    self.vae_model_video.model = self.vae_model_video.model.to(
                        self.device
                    )
                    self.vae_model_audio = self.vae_model_audio.to(self.device)

                if is_i2v:
                    video_noise[:, :1] = latents_images

                # Decode audio
                audio_latents_for_vae = audio_noise.unsqueeze(0).transpose(1, 2)  # 1, c, l
                generated_audio = self.vae_model_audio.wrapped_decode(audio_latents_for_vae)
                generated_audio = generated_audio.squeeze().cpu().float().numpy()
                
                # Decode video  
                video_latents_for_vae = video_noise.unsqueeze(0)  # 1, c, f, h, w
                generated_video = self.vae_model_video.wrapped_decode(video_latents_for_vae)
                generated_video = generated_video.squeeze(0).cpu().float().numpy()  # c, f, h, w
                if self.cpu_offload:
                    self.offload_to_cpu(self.vae_model_video.model)
                    self.offload_to_cpu(self.vae_model_audio)
            return generated_video, generated_audio, image


        except Exception as e:
            logging.error(traceback.format_exc())
            return None
        
        

    def trainable_modules(self):
        trainable_modules = filter(lambda p: p.requires_grad, self.parameters())
        return trainable_modules
    
    
    def training_loss_av2av(self, **inputs):
        timestep_id = torch.randint(0, 1000, (1,))
        timestep = self.scheduler.timesteps[timestep_id].to(dtype=self.target_dtype, device=self.device)

        video_noise = torch.randn_like(inputs["video_result_latents"])
        audio_noise = torch.randn_like(inputs["audio_result_latents"])
        video_latents = self.scheduler.add_noise(inputs["video_result_latents"], video_noise, timestep)
        audio_latents = self.scheduler.add_noise(inputs["audio_result_latents"], audio_noise, timestep)
        
        _patch_size_h, _patch_size_w = self.model.video_model.patch_size[1], self.model.video_model.patch_size[2]
        max_seq_len_video = video_noise.shape[1] * video_noise.shape[2] * video_noise.shape[3] // (_patch_size_h*_patch_size_w)
            
        training_video_target = video_noise - inputs["video_result_latents"]
        training_audio_target = audio_noise - inputs["audio_result_latents"]
        
        video_latents = self._maybe_concat_edit_latents(video_latents, inputs["video_ori_latents"], dim=0)
        audio_latents = self._maybe_concat_edit_latents(audio_latents, inputs["audio_ori_latents"], dim=1)
        


        forward_args = {
            'audio_context': [inputs["text_embeddings"]],
            'vid_context': [inputs["text_embeddings"]],
            'vid_seq_len': max_seq_len_video,
            'audio_seq_len': audio_noise.shape[0],
        }
        if self.use_siga:
            forward_args.update({
                'vid_source': [inputs["video_ori_latents"]],
                'audio_source': [inputs["audio_ori_latents"]],
            })

        video_noise_pred, audio_noise_pred = self.model(
            vid=[video_latents],
            audio=[audio_latents],
            t=timestep,
            **forward_args
        )
        
        video_noise_pred = video_noise_pred[0]
        audio_noise_pred = audio_noise_pred[0]
        
        loss_video = torch.nn.functional.mse_loss(video_noise_pred.float(), training_video_target.float())
        loss_audio = torch.nn.functional.mse_loss(audio_noise_pred.float(), training_audio_target.float())
        loss = loss_video * 0.85 + loss_audio * 0.15

        return loss
    
    def training_loss_video(self, **inputs):
        
        timestep_id = torch.randint(0, 1000, (1,))
        timestep = self.scheduler.timesteps[timestep_id].to(dtype=self.target_dtype, device=self.device)

        video_noise = torch.randn_like(inputs["video_result_latents"])
        video_latents = self.scheduler.add_noise(inputs["video_result_latents"], video_noise, timestep)
        
        _patch_size_h, _patch_size_w = self.model.video_model.patch_size[1], self.model.video_model.patch_size[2]
        max_seq_len_video = video_noise.shape[1] * video_noise.shape[2] * video_noise.shape[3] // (_patch_size_h*_patch_size_w)
            
        training_video_target = video_noise - inputs["video_result_latents"]
        
        video_latents = self._maybe_concat_edit_latents(video_latents, inputs["video_ori_latents"], dim=0)
        


        forward_args = {
            'audio_context': None,
            'vid_context': [inputs["text_embeddings"]],
            'vid_seq_len': max_seq_len_video,
            'audio_seq_len': None,
        }
        if self.use_siga:
            forward_args.update({
                'vid_source': [inputs["video_ori_latents"]],
            })

        video_noise_pred, audio_noise_pred = self.model(
            vid=[video_latents],
            audio=None,
            t=timestep,
            **forward_args
        )
        
        video_noise_pred = video_noise_pred[0]
        
        loss = torch.nn.functional.mse_loss(video_noise_pred.float(), training_video_target.float())

        return loss
    
    def training_loss_audio(self, **inputs):
        timestep_id = torch.randint(0, 1000, (1,))
        timestep = self.scheduler.timesteps[timestep_id].to(dtype=self.target_dtype, device=self.device)


        audio_noise = torch.randn_like(inputs["audio_result_latents"])
        audio_latents = self.scheduler.add_noise(inputs["audio_result_latents"], audio_noise, timestep)
        training_audio_target = audio_noise - inputs["audio_result_latents"]

        audio_latents = self._maybe_concat_edit_latents(audio_latents, inputs["audio_ori_latents"], dim=1)
        


        forward_args = {
            'audio_context': [inputs["text_embeddings"]],
            'vid_context': None,
            'vid_seq_len': None,
            'audio_seq_len': audio_noise.shape[0],
        }
        if self.use_siga:
            forward_args.update({
                'audio_source': [inputs["audio_ori_latents"]],
            })

        video_noise_pred, audio_noise_pred = self.model(
            vid = None,
            audio=[audio_latents],
            t=timestep,
            **forward_args
        )
        
        audio_noise_pred = audio_noise_pred[0]
        loss = torch.nn.functional.mse_loss(audio_noise_pred.float(), training_audio_target.float())

        return loss
    
    
    def trainable_param_names(self):
        trainable_param_names = list(filter(lambda named_param: named_param[1].requires_grad, self.named_parameters()))
        trainable_param_names = set([named_param[0] for named_param in trainable_param_names])
        return trainable_param_names
    
    def export_trainable_state_dict(self, state_dict, remove_prefix=None):
        trainable_param_names = self.trainable_param_names()
        state_dict = {name: param for name, param in state_dict.items() if name in trainable_param_names}
        if remove_prefix is not None:
            state_dict_ = {}
            for name, param in state_dict.items():
                if name.startswith(remove_prefix):
                    name = name[len(remove_prefix):]
                state_dict_[name] = param
            state_dict = state_dict_
        return state_dict
    
    def offload_to_cpu(self, model):
        model = model.cpu()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()

        return model

    def get_scheduler_time_steps(self, sampling_steps, solver_name='unipc', device=0, shift=5.0):
        torch.manual_seed(4)

        if solver_name == 'unipc':
            sample_scheduler = FlowUniPCMultistepScheduler(
                num_train_timesteps=1000,
                shift=1,
                use_dynamic_shifting=False)
            sample_scheduler.set_timesteps(
                sampling_steps, device=device, shift=shift)
            timesteps = sample_scheduler.timesteps

        elif solver_name == 'dpm++':
            sample_scheduler = FlowDPMSolverMultistepScheduler(
                num_train_timesteps=1000,
                shift=1,
                use_dynamic_shifting=False)
            sampling_sigmas = get_sampling_sigmas(sampling_steps, shift=shift)
            timesteps, _ = retrieve_timesteps(
                sample_scheduler,
                device=device,
                sigmas=sampling_sigmas)
            
        elif solver_name == 'euler':
            sample_scheduler = FlowMatchEulerDiscreteScheduler(
                shift=shift
            )
            timesteps, sampling_steps = retrieve_timesteps(
                sample_scheduler,
                sampling_steps,
                device=device,
            )
        
        else:
            raise NotImplementedError("Unsupported solver.")
        
        return sample_scheduler, timesteps
