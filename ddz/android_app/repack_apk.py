"""重打包 APK —— 修正 asset 路径分隔符 + 塞入 classes.dex + resources.arsc/classes.dex 用 STORED。

为什么需要这一步：
  aapt2 link 在 Windows 上会把子目录型 asset 存成 assets/js\engine.js（反斜杠），
  Android AssetManager 只认正斜杠，WebView 会因此找不到 js/*.js。
  另外，targetSdk >= 30 要求 resources.arsc 未压缩（Stored）且 4 字节对齐，
  否则 PackageManager 判定 APK 为"无效安装包"。

  .NET ZipFile.CreateEntry(name, NoCompression) 写入数据后 CompressionMethod
  仍被记录为 Deflate（实测），所以改用 Python zipfile，ZIP_STORED 行为可靠。

用法：python repack_apk.py <base.apk> <classes.dex> <out.apk>
"""
import sys
import os
import zipfile

# targetSdk >= 30 要求 resources.arsc 未压缩；classes.dex 也建议 stored 以便 zipalign 对齐
STORED = {"resources.arsc", "classes.dex"}


def repack(base_apk: str, dex_path: str, out_apk: str) -> None:
    with zipfile.ZipFile(base_apk, "r") as zin, \
         zipfile.ZipFile(out_apk, "w", zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            name = item.filename.replace("\\", "/")
            method = zipfile.ZIP_STORED if name in STORED else zipfile.ZIP_DEFLATED
            data = zin.read(item.filename)
            new_info = zipfile.ZipInfo(filename=name, date_time=item.date_time)
            new_info.compress_type = method
            new_info.external_attr = item.external_attr
            new_info.create_system = item.create_system
            zout.writestr(new_info, data)
        # 追加 classes.dex（d8 产物，不在 base.apk 里）
        with open(dex_path, "rb") as f:
            dex_data = f.read()
        dex_info = zipfile.ZipInfo(filename="classes.dex")
        dex_info.compress_type = zipfile.ZIP_STORED
        zout.writestr(dex_info, dex_data)
    print(f"repacked -> {out_apk} ({os.path.getsize(out_apk)} bytes)")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        print("usage: repack_apk.py <base.apk> <classes.dex> <out.apk>", file=sys.stderr)
        sys.exit(1)
    repack(sys.argv[1], sys.argv[2], sys.argv[3])
