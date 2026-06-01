import torch
import tarfile
import json
import io
import os
import math
from datetime import date
from src.models_mae_cfm import MaskedAutoencoderViT
# from src.model_vit import vit_base_patch16

# ---------- 1. 配置参数 ----------
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
TAR_PATH = '/mnt/ht2-nas2/00-model/00-ds/Copernicus-FM/h5towds/datasets/example-000000.tar'
TAR_PATH_TEST4 = '/mnt/qh2-nas3/EO_Pretrian_Data_zhejiang_Corpernius_fmt/test4/example-000000.tar'
MODEL_WEIGHTS = '/mnt/ht2-nas2/00-model/00-ds/Copernicus-FM/h5towds/Copernicus-FM/src/output_dir/checkpoint-28.pth'

MODALITIES = {
    's1_grd': {
        'wvs': [5.6e7, 5.6e7],
        'bws': [1e9, 1e9],
        'kernel_size': 16
    },
    's2_toa': {
        'wvs': [440, 490, 560, 665, 705, 740, 783, 842, 860, 940, 1370, 1610, 2190,440, 490, 560, 665, 705, 740, 783, 842, 860, 940, 1370, 1610, 2190],
        'bws': [20, 65, 35, 30, 15, 15, 20, 115, 20, 20, 30, 90, 180,20, 65, 35, 30, 15, 15, 20, 115, 20, 20, 30, 90, 180],
        'kernel_size': 16
    }
}
PATCH_AREA = (16 * 10 / 1000) ** 2


# ---------- 2. 辅助工具函数 ----------

def parse_metadata(meta_input):

    def extract_str(item):
        if isinstance(item, list):
            return extract_str(item[0]) if len(item) > 0 else None
        return item

    meta_str = extract_str(meta_input)
    if not meta_str or not isinstance(meta_str, str):
        return float('nan'), float('nan'), float('nan')

    try:
        parts = meta_str.split('/')
        coord_part = parts[1] if len(parts) >= 2 else parts[0]
        segs = coord_part.split('_')
        lon, lat = float(segs[-2]), float(segs[-1])  # 提取经纬度

        date_str = parts[-1][:8]
        delta = (date(int(date_str[:4]), int(date_str[4:6]), int(date_str[6:8])) - date(1970, 1, 1)).days
    except:
        lon = lat = delta = float('nan')
    return lon, lat, delta


def read_tensor_from_tar(tar, member_name):
    """读取并转换 Dtype """
    f = tar.extractfile(tar.getmember(member_name))
    tensor = torch.load(io.BytesIO(f.read()), map_location='cpu')
    return tensor.to(torch.float32) if tensor.dtype != torch.float32 else tensor


# ---------- 3. 主推理流程 ----------

def run_inference():
    # 加载模型
    model = MaskedAutoencoderViT(embed_dim=768,depth=12,num_heads=12,decoder_embed_dim=512,decoder_depth=8,decoder_num_heads=16,mlp_ratio=4).to(DEVICE)
    # checkpoint = torch.load(MODEL_WEIGHTS, map_location='cpu', weights_only=False)
    # state_dict = checkpoint['model'] if 'model' in checkpoint else checkpoint
    # msg = model.load_state_dict(state_dict,strict=False)
    # model.eval()

    with tarfile.open(TAR_PATH_TEST4, 'r') as tar:
        all_files = tar.getnames()
        sample_keys = sorted(list(set(f.split('.')[0] for f in all_files if f.endswith('.pth'))))

        for sample_key in sample_keys:
            output1_dict = {'s1_grd': [], 's2_toa': []}
            final_output1 = {}
            final_output2 = {}
            final_output3 = {}

            json_member = tar.getmember(f"{sample_key}.json")
            json_meta = json.load(tar.extractfile(json_member))

            for mod in output1_dict.keys():
                pth_name = f"{sample_key}.{mod}.pth"
                if pth_name not in all_files: continue

                tensor = read_tensor_from_tar(tar, pth_name)
                # if tensor.dim() == 5: tensor = tensor[0]  # 取 N=0

                N, T, C, H, W = tensor.shape
                k = MODALITIES[mod]['kernel_size']
                gh, gw = H // k, W // k

                meta_list = json_meta.get(mod, [])
                
                for t in range(T):
                    img = tensor[:, t].to(DEVICE).float()
                    lon, lat, d = parse_metadata(meta_list[t]) if t < len(meta_list) else (0, 0, 0)
                    meta = torch.tensor([[lon, lat, d, PATCH_AREA]], dtype=torch.float32).repeat(N,1).to(DEVICE)

                    with torch.no_grad():
                        # --- 核心修改：调用 forward_encoder 获取全量 Token ---
                        # 这样返回的 latent 大小将是 [1, 1 + gh*gw, 768]
                        latent, _, _ = model.forward_encoder(
                            key=mod, x=img, mask_ratio=0,  # 推理时不使用掩码
                            wave_list=MODALITIES[mod]['wvs'],
                            bandwidth=MODALITIES[mod]['bws'],
                            input_mode='spectral', meta_info=meta,kernel_size=k
                        )

                    # 移除 CLS Token 并还原空间维度 [1, gh, gw, 768]
                    spatial_feat = latent[:, 1:, :].view(N, 1, gh, gw, -1).cpu()
                    output1_dict[mod].append(spatial_feat)

                # 将当前 Batch 的 T 个时间点拼起来
                if output1_dict[mod]:
                    final_output1[mod]= torch.cat(output1_dict[mod], dim=1)

                

            # --- 最终输出 ---
            # # Output 1: 时序拼接 [T, gh, gw, 768]
            # final_output1 = {k: torch.cat(v, dim=0) for k, v in timestep_results.items() if v}

            # Output 2: 在时间维度 T（dim = 1）取平均 [1, gh, gw, 768]
            final_output2 = {k: v.mean(dim=1) for k, v in final_output1.items()}

            # Output 3: 跨模态平均 [1, gh, gw, 768]
            if 's1_grd' in final_output2 and 's2_toa' in final_output2:
                feat_s1 = final_output2['s1_grd'] 
                feat_s2 = final_output2['s2_toa']
                min_n = min(feat_s1.size(0),feat_s2.size(0))
                # final_output3 = (final_output2['s1_grd'] + final_output2['s2_toa']) / 2
                final_output3 = (feat_s1[:min_n] + feat_s2[:min_n]) / 2

            # 打印验证结果
            for mod in final_output1:
                print(f"\nSample {sample_key}[Modality]:{mod}")
                print(f"Sample {sample_key} ouput1(Time-Stacked) Shape:{final_output1[mod].shape}")
                print(f"Sample {sample_key} ouput2(Temporal Mean) Shape:{final_output2[mod].shape}")
                # print(f"Sample {sample_key} Mean Value:{final_output2[mod].mean().item():.4f}")
            if final_output3 is not None:
                print(f"\nSample {sample_key} Fused Shape: {final_output3.shape}")
                # print(f"Sample {sample_key} Fused Mean Value:{final_output3[mod].mean().item():.4f}")


if __name__ == "__main__":
    run_inference()