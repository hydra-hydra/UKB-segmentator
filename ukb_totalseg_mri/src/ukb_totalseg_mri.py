#!/usr/bin/env python3
import os
import dxpy
import subprocess
import tarfile
import re
import glob
import urllib.request
import shutil

@dxpy.entry_point('main')
def main(mri_zips):
    # ==========================================
    # 1. 全局初始化（当前机器生命周期内只执行一次！）
    # ==========================================
    print("Installing dependencies ONLY ONCE...")
    subprocess.check_call(["pip", "install", "--no-cache-dir", "TotalSegmentator", "nibabel", "numpy"])

    import numpy as np
    import nibabel as nib

    print("Upgrading dcm2niix ONLY ONCE...")
    subprocess.check_call("curl -fLO https://github.com/rordenlab/dcm2niix/releases/latest/download/dcm2niix_lnx.zip", shell=True)
    subprocess.check_call("unzip -o -q dcm2niix_lnx.zip -d /usr/local/bin/", shell=True)
    subprocess.check_call("chmod +x /usr/local/bin/dcm2niix", shell=True)
    
    print("Configuring network opener ONLY ONCE...")
    opener = urllib.request.build_opener()
    opener.addheaders = [('User-Agent', 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)')]
    urllib.request.install_opener(opener)

    SERIES_TO_PART_MAP = {
        1: 'part1_neck', 2: 'part1_neck', 3: 'part1_neck', 4: 'part1_neck',
        5: 'part2_chest', 6: 'part2_chest', 7: 'part2_chest', 8: 'part2_chest',
        9: 'part3_abdomen', 10: 'part3_abdomen', 11: 'part3_abdomen', 12: 'part3_abdomen',
        13: 'part4_pelvis', 14: 'part4_pelvis', 15: 'part4_pelvis', 16: 'part4_pelvis',
        17: 'part5_thighs', 18: 'part5_thighs', 19: 'part5_thighs', 20: 'part5_thighs',
        21: 'part6_calves', 22: 'part6_calves', 23: 'part6_calves', 24: 'part6_calves',
    }
    organ_mapping = {
        'spleen': 1, 'kidney_right': 2, 'kidney_left': 3, 'liver': 4,
        'pancreas': 5, 'vertebrae': 6, 'heart': 7, 'femur_left': 8, 'femur_right': 9
    }
    roi_list = list(organ_mapping.keys())

    # ==========================================
    # 2. 循环处理传进来的多个 ZIP 文件
    # ==========================================
    output_dxlinks = []
    
    for i, zip_link in enumerate(mri_zips):
        print(f"\n=======================================================")
        print(f"🔥 Starting processing for Sample {i+1}/{len(mri_zips)}")
        print(f"=======================================================")
        
        # 每次循环创建全新的临时目录
        work_dir = f"/tmp/mri_processing_{i}"
        input_zip_path = os.path.join(work_dir, "input.zip")
        extract_dir = os.path.join(work_dir, "extracted")
        nifti_dir = os.path.join(work_dir, "nifti")
        custom_out_dir = os.path.join(work_dir, "custom_masks")
        
        for d in [work_dir, extract_dir, nifti_dir, custom_out_dir]:
            os.makedirs(d, exist_ok=True)

        try:
            # 下载与解压
            dxpy.download_dxfile(zip_link, input_zip_path)
            subprocess.check_call(["unzip", "-o", "-q", input_zip_path, "-d", extract_dir])
            subprocess.call(["/usr/local/bin/dcm2niix", "-z", "y", "-f", "%p_%s_%d", "-o", nifti_dir, extract_dir])
            
            nifti_files = glob.glob(os.path.join(nifti_dir, '*.nii.gz'))
            water_files = [f for f in nifti_files if re.search(r'_W[a-z]?\.nii\.gz$', f)]
            
            for w_file in sorted(water_files):
                filename = os.path.basename(w_file)
                match = re.search(r'_(\d+)_', filename)
                part_name = "unknown_part"
                if match:
                    series_number = int(match.group(1))
                    part_name = SERIES_TO_PART_MAP.get(series_number, f"series_{series_number}")
                    
                seg_out_dir = os.path.join(work_dir, f"seg_{part_name}")
                os.makedirs(seg_out_dir, exist_ok=True)
                
                # 纯命令行调用 (TotalSegmentator 会在跑第一个样本时自动下载权重并存入 ~/.totalsegmentator)
                # 后面的 9 个样本将直接复用这些权重，秒开预测！
                ts_cmd = [
                    "TotalSegmentator", "-i", w_file, "-o", seg_out_dir,
                    "--task", "total_mr", "--fast", "--device", "cpu", "--roi_subset"
                ] + roi_list

                try:
                    env = os.environ.copy()
                    env["OMP_NUM_THREADS"] = "4"
                    subprocess.check_call(ts_cmd, env=env)
                except subprocess.CalledProcessError as e:
                    print(f"Skipping {part_name} due to TS error.")
                    continue
                    
                # 标签合并
                try:
                    ref_img = nib.load(w_file)
                    ref_data = ref_img.get_fdata()
                    final_mask = np.zeros(ref_data.shape, dtype=np.uint8)
                    organs_found = []
                    for organ, label_val in organ_mapping.items():
                        mask_path = os.path.join(seg_out_dir, f"{organ}.nii.gz")
                        if os.path.exists(mask_path):
                            mask_data = nib.load(mask_path).get_fdata()
                            final_mask[mask_data > 0] = label_val
                            organs_found.append(organ)
                    
                    if organs_found:
                        fragment_match = re.search(r'_W([a-z]?)\.nii\.gz$', filename)
                        fragment_suffix = f"_{fragment_match.group(1)}" if fragment_match and fragment_match.group(1) else ""
                        custom_nifti_name = f"{part_name}{fragment_suffix}_custom_seg.nii.gz"
                        custom_nifti_path = os.path.join(custom_out_dir, custom_nifti_name)
                        final_img = nib.Nifti1Image(final_mask, ref_img.affine, ref_img.header)
                        final_img.header.set_data_dtype(np.uint8)
                        nib.save(final_img, custom_nifti_path)
                except Exception as e:
                    print(f"Merge error for {part_name}: {e}")

            # 打包与上传
            file_details = dxpy.describe(zip_link)
            original_name = file_details['name'].replace(".zip", "")
            output_tar_name = f"{original_name}_refined_masks.tar.gz"
            output_tar_path = os.path.join(work_dir, output_tar_name)
            
            with tarfile.open(output_tar_path, "w:gz") as tar:
                tar.add(custom_out_dir, arcname=f"{original_name}_masks")
                
            seg_results = dxpy.upload_local_file(output_tar_path)
            output_dxlinks.append(dxpy.dxlink(seg_results))
            print(f"✅ Successfully processed and uploaded sample {original_name}")

        except Exception as e:
            print(f"❌ Critical error on sample {i+1}: {e}")
        
        finally:
            # 🔥 极其重要：清理硬盘！防止下一个样本把云端硬盘撑爆！
            print(f"Cleaning up disk space for sample {i+1}...")
            shutil.rmtree(work_dir, ignore_errors=True)

    return { "seg_results": output_dxlinks }