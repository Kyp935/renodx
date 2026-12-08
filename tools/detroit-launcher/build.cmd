@echo off
setlocal
cd /d "%~dp0"
set "CSC=%WINDIR%\Microsoft.NET\Framework64\v4.0.30319\csc.exe"
if not exist "%CSC%" set "CSC=%WINDIR%\Microsoft.NET\Framework\v4.0.30319\csc.exe"
if not exist "%CSC%" (
  echo Could not find the Windows C# compiler ^(csc.exe^).
  exit /b 1
)
if not exist "dist" mkdir "dist"
if not exist "dist\mod" mkdir "dist\mod"
if not exist "dist\mod\rt" mkdir "dist\mod\rt"
"%CSC%" /nologo /target:winexe /optimize+ /out:"dist\Detroit DGI Launcher.exe" /win32icon:"dgi.ico" /reference:System.dll /reference:System.Windows.Forms.dll /reference:System.Drawing.dll "Launcher.cs"
if errorlevel 1 exit /b 1
echo Built dist\Detroit DGI Launcher.exe
echo Put the built add-ons (renodx-detroitbecomehuman.addon64, renodx-detroitbecomehuman-effects.addon64) and the
echo three amd_fidelityfx_*_vk.dll files in dist\mod\, and the ray-tracing build of the effects add-on in dist\mod\rt\.
