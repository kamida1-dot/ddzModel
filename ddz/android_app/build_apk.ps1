﻿# 构建斗地主 APK —— 不依赖 Android Studio / Gradle，只用 cmdline-tools 里的命令行工具。
#
# 为什么手写这套流程：
#   这台机器上没有 Android Studio，装 Gradle + AGP 只为打一个单 Activity 的包不划算。
#   用 aapt2 / javac / d8 / zipalign / apksigner 五个工具串一遍（正是 Gradle 在下面做的事），
#   依赖只有 .toolchain/ 下那两个 zip，任何机器上都能复现。
#
# 为什么全程用「相对路径」：
#   本项目根目录名含中文（游戏脚本）。aapt2.exe 是原生程序，拿到含非 ASCII 的绝对路径
#   会报 "failed to open directory"，但把工作目录切到 android_app 后改用相对路径（res、
#   assets、..\..\.toolchain\...）它就能正常打开。所以下面的路径一律相对，别改成绝对路径。
#
# 依赖（本脚本不管下载，只管用）：
#   .toolchain/jdk/*/bin               （keytool、javac）
#   .toolchain/sdk/build-tools/34.0.0 （aapt2、d8、zipalign、apksigner）
#   .toolchain/sdk/platforms/android-34/android.jar
#
# 跑法：
#   powershell -ExecutionPolicy Bypass -File ddz/android_app/build_apk.ps1
# 产物：ddz/android_app/build/DDZ.apk

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'

# 控制台按 UTF-8 输出，否则中文提示在 GBK 控制台下会变乱码
$OutputEncoding = [System.Text.Encoding]::UTF8
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

$Root = Split-Path -Parent $MyInvocation.MyCommand.Path          # ddz/android_app
Set-Location $Root                                               # 关键：所有路径相对此目录

$JdkHome = (Get-ChildItem '..\..\.toolchain\jdk' -Directory | Select-Object -First 1).FullName
$BT = '..\..\.toolchain\sdk\build-tools\34.0.0'
$Aapt2 = Join-Path $BT 'aapt2.exe'
$D8 = Join-Path $BT 'd8.bat'
$ZipAlign = Join-Path $BT 'zipalign.exe'
$ApkSigner = Join-Path $BT 'apksigner.bat'
$AJar = '..\..\.toolchain\sdk\platforms\android-34\android.jar'

$env:JAVA_HOME = $JdkHome

foreach ($p in @($Aapt2, $D8, $ZipAlign, $ApkSigner, $AJar, $JdkHome)) {
    if (-not (Test-Path $p)) { throw "缺少依赖：$p —— 先按 docs 里的说明准备好 .toolchain" }
}

$ResZip = 'build\res.zip'
$Gen = 'build\gen'
$Classes = 'build\classes'
$DexDir = 'build\dex'
$Base = 'build\base.apk'
$Aligned = 'build\aligned.apk'
$Final = 'build\DDZ.apk'
$Ks = 'ddz-release.keystore'

Remove-Item 'build' -Recurse -Force -ErrorAction SilentlyContinue
New-Item -ItemType Directory -Force -Path $Gen, $Classes, $DexDir | Out-Null

Write-Host '[1/6] aapt2 compile 资源 ...'
& $Aapt2 compile --dir res -o $ResZip
if ($LASTEXITCODE -ne 0) { throw 'aapt2 compile 失败' }

Write-Host '[2/6] aapt2 link（打包资源 + assets，生成 R.java）...'
& $Aapt2 link -o $Base -I $AJar --manifest AndroidManifest.xml `
    -A assets --java $Gen `
    --min-sdk-version 21 --target-sdk-version 34 `
    --version-code 3 --version-name 2.3 $ResZip
if ($LASTEXITCODE -ne 0) { throw 'aapt2 link 失败' }

Write-Host '[3/6] javac 编译 Java 源码 ...'
$sources = @(
    (Join-Path $Gen 'com\kamida\ddz\R.java'),
    'java\com\kamida\ddz\MainActivity.java'
)
& "$JdkHome\bin\javac.exe" -encoding UTF-8 -source 8 -target 8 -bootclasspath $AJar -d $Classes @sources
if ($LASTEXITCODE -ne 0) { throw 'javac 失败' }

Write-Host '[4/6] d8 转 dex ...'
$classFiles = Get-ChildItem $Classes -Recurse -Filter *.class | ForEach-Object { $_.FullName }
& $D8 --release --lib $AJar --min-api 21 --output $DexDir @classFiles
if ($LASTEXITCODE -ne 0) { throw 'd8 失败' }

Write-Host '[5/6] 重打包（修正 asset 分隔符 + 塞入 classes.dex，resources.arsc 用 STORED）并 zipalign 对齐 ...'
# 这一步不是多余：aapt2 在 Windows 上把子目录型 asset 存成了 assets/js\engine.js（反斜杠），
# Android 的 AssetManager 只认正斜杠，WebView 会因此找不到 js/*.js。所以重打一遍 zip 把
# 分隔符统一成 '/'。顺带把 resources.arsc 设为 STORED —— targetSdk >= 30 要求它未压缩且对齐。
# 注意：.NET ZipFile.CreateEntry(NoCompression) 实测仍写入 DEFLATE，导致 Android 判定"无效安装包"，
# 改用 Python zipfile，ZIP_STORED 行为可靠。
$Packed = Join-Path (Resolve-Path 'build').Path 'packed.apk'
$DexPath = (Resolve-Path (Join-Path $DexDir 'classes.dex')).Path
python repack_apk.py $Base $DexPath $Packed
if ($LASTEXITCODE -ne 0) { throw 'repack_apk.py 失败' }
& $ZipAlign -p -f 4 $Packed $Aligned
if ($LASTEXITCODE -ne 0) { throw 'zipalign 失败' }

Write-Host '[6/6] 生成签名并 apksigner 签名 ...'
if (-not (Test-Path $Ks)) {
    & "$JdkHome\bin\keytool.exe" -genkeypair -keystore $Ks -alias ddz -keyalg RSA -keysize 2048 `
        -validity 10000 -storepass android -keypass android `
        -dname 'CN=DDZ Demo,O=kamida,C=CN'
    if ($LASTEXITCODE -ne 0) { throw 'keytool 失败' }
}
& $ApkSigner sign --ks $Ks --ks-pass pass:android --key-pass pass:android `
    --min-sdk-version 21 --out $Final $Aligned
if ($LASTEXITCODE -ne 0) { throw 'apksigner sign 失败' }
& $ApkSigner verify --print-certs $Final
if ($LASTEXITCODE -ne 0) { throw 'apksigner verify 失败' }

$size = [math]::Round((Get-Item $Final).Length / 1MB, 2)
Write-Host ""
Write-Host "构建成功 -> $Root\build\DDZ.apk（$size MB）"
