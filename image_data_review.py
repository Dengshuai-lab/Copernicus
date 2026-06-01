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
# TAR_PATH_TEST4 = '/mnt/qh2-nas3/EO_Pretrian_Data_zhejiang_Corpernius_fmt/test4/example-000000.tar'
TAR_PATH_TEST4_LIST = ['/mnt/qh2-nas3/EO_Pretrian_Data_zhejiang_Corpernius_fmt/test4/example-000000.tar',
                       '/mnt/qh2-nas3/EO_Pretrian_Data_zhejiang_Corpernius_fmt/test4/example-000001.tar',
                       '/mnt/qh2-nas3/EO_Pretrian_Data_zhejiang_Corpernius_fmt/test4/example-000002.tar',
                       '/mnt/qh2-nas3/EO_Pretrian_Data_zhejiang_Corpernius_fmt/test4/example-000003.tar']
MODEL_WEIGHTS = '/mnt/ht2-nas2/00-model/00-ds/Copernicus-FM/h5towds/Copernicus-FM/src/output_dir/checkpoint-28.pth'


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


def get_zero_ratio(tensor: torch.Tensor, eps:float = 1e-8) -> float:
    # 计算tensor中近似为0的元素比例
    flat = tensor.flatten()
    mask = torch.abs(flat) < eps
    zero_count = mask.sum().item()
    total_count = flat.numel()
    ratio = round(zero_count/total_count,4)
    return ratio

def run_inference():
    # 加载模型
    model = MaskedAutoencoderViT(embed_dim=768,depth=12,num_heads=12,decoder_embed_dim=512,decoder_depth=8,decoder_num_heads=16,mlp_ratio=4).to(DEVICE)
    # checkpoint = torch.load(MODEL_WEIGHTS, map_location='cpu', weights_only=False)
    # state_dict = checkpoint['model'] if 'model' in checkpoint else checkpoint
    # msg = model.load_state_dict(state_dict,strict=False)
    # model.eval()


    current_dir = os.path.dirname(os.path.abspath(__file__))
    filename = "data_review.txt"
    save_path = os.path.join(current_dir, filename)
    if os.path.exists(save_path):
        os.remove(save_path)
    
    for TAR_PATH_TEST4 in TAR_PATH_TEST4_LIST:
        result1 = []
        result2 = []
        

        with tarfile.open(TAR_PATH_TEST4, 'r') as tar:
            print(f"处理文件{TAR_PATH_TEST4}")
            all_files = tar.getnames()            
            sample_keys = sorted(list(set(f.split('.')[0] for f in all_files if f.endswith('.pth'))))

            with open(save_path, "a", encoding="utf-8") as f:  # 'a'表示从末尾写如
                f.write(f"处理文件{TAR_PATH_TEST4}\n")


            for sample_key in sample_keys:
                with open(save_path, "a", encoding="utf-8") as f:  # 'a'表示从末尾写如
                    f.write(f"sample_key:{sample_key}\n")
                output_shape_dict = {'s1_grd': [], 's2_toa': [], 's3_olci':[], 's5p_co':[], 's5p_no2':[], 's5p_o3':[], 's5p_so2':[], 'dem':[]}
                output_ratio_dict = {'s1_grd': 100.0, 's2_toa': 100.0, 's3_olci':100.0, 's5p_co':100.0, 's5p_no2':100.0, 's5p_o3':100.0, 's5p_so2':100.0, 'dem':100.0}
                final_output1 = {}
                final_output2 = {}
                final_output3 = {}

                json_member = tar.getmember(f"{sample_key}.json")
                json_meta = json.load(tar.extractfile(json_member))

                for mod in output_shape_dict.keys():
                    pth_name = f"{sample_key}.{mod}.pth"
                    if pth_name not in all_files: continue

    
                    tensor = read_tensor_from_tar(tar, pth_name)
                    # if tensor.dim() == 5: tensor = tensor[0]  # 取 N=0

                    print (tensor.shape)
                    one_shape = list(tensor.shape)
                    output_shape_dict[mod] = one_shape

                    
                    ratio = get_zero_ratio(tensor)
                    output_ratio_dict[mod] = ratio
                result1.append(output_shape_dict)
                result2.append(output_ratio_dict)
                print(f"zero_ratio: {output_ratio_dict}\n")
                print(f"shape: {output_shape_dict}\n")

                with open(save_path, "a", encoding="utf-8") as f:  # 'a'表示从末尾写如
                    f.write(f"zero_ratio: {result2}\n")
                    f.write(f"shape: {result1}\n")
                    print("写入文件")
    print("检查完毕")




if __name__ == "__main__":
    run_inference()