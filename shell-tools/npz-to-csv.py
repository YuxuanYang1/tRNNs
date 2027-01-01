import numpy as np
import csv
import os

def save_matrix_to_csv(arr, name, out_dir):
    path = os.path.join(out_dir, f"{name}.csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        for row in arr:
            writer.writerow(row)
    print(f"✅ {name} -> {path}")

def save_dict_to_csv(d, name, out_dir):
    path = os.path.join(out_dir, f"{name}.csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["key", "value"])
        for k, v in d.items():
            writer.writerow([k, v])
    print(f"✅ {name} -> {path}")

def npz_to_csv(npz_path, output_folder):
    if not os.path.exists(npz_path):
        print(f"❌ 文件不存在：{npz_path}")
        return
    os.makedirs(output_folder, exist_ok=True)

    data = np.load(npz_path, allow_pickle=True)

    if "epochs" in data.files and "losses" in data.files:
        ep = data["epochs"].ravel()
        lo = data["losses"].ravel()
        out_path = os.path.join(output_folder, "history.csv")
        with open(out_path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["epoch", "loss"])
            for e, l in zip(ep, lo):
                w.writerow([e, l])
        print(f"✅ 合并训练曲线 -> {out_path}")
        skip = {"epochs", "losses"}
    else:
        skip = set()

    for key in data.files:
        if key in skip:
            continue
        item = data[key]
        if item.dtype == "O":
            try:
                pyobj = item.item()
                if isinstance(pyobj, dict):
                    save_dict_to_csv(pyobj, key, output_folder)
                else:
                    out_path = os.path.join(output_folder, f"{key}.csv")
                    with open(out_path, "w", newline="", encoding="utf-8") as f:
                        csv.writer(f).writerow([pyobj])
                    print(f"✅ {key}（标量）保存完成")
            except Exception as e:
                print(f"⚠ 跳过 {key}: {e}")
        else:
            arr = item
            if arr.ndim == 1:
                arr = arr.reshape(-1, 1)
            save_matrix_to_csv(arr, key, output_folder)

    print(f"\n全部导出完成，输出目录：{output_folder}")

if __name__ == "__main__":
    print("当前工作目录：", os.getcwd())
    file = input("请输入文件名：").strip()
    output = input("请输入输出文件夹：").strip()
    npz_to_csv(file, output)