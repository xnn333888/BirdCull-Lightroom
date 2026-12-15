Unicode true
RequestExecutionLevel user
!include "LogicLib.nsh"
!include "WinVer.nsh"
!include "x64.nsh"

!define PowerShell "$WINDIR\System32\WindowsPowerShell\v1.0\powershell.exe"
!define LaunchArgs '-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File "$LOCALAPPDATA\BirdCull\OpenBirdCull.ps1"'
!define UninstallKey "Software\Microsoft\Windows\CurrentVersion\Uninstall\BirdCull"

Name "BirdCull ${BirdCullVersion}"
InstallDir "$LOCALAPPDATA\BirdCull\setup"
OutFile "${OutputFile}"
; NSIS keeps its data block under 2 GB. Solid compression counts the whole
; uncompressed payload against that, which the NVIDIA edition (CUDA libraries)
; exceeds, so it compresses file by file instead.
!ifdef PerFileCompression
SetCompressor lzma
!else
SetCompressor /SOLID lzma
!endif
ShowInstDetails show
Page components
Page instfiles
UninstPage uninstConfirm
UninstPage instfiles

Function .onInit
    ${IfNot} ${RunningX64}
    ${OrIfNot} ${AtLeastWin10}
        MessageBox MB_ICONSTOP "BirdCull requires Windows 10 or later on a 64-bit x86 PC."
        Abort
    ${EndIf}
    SetRegView 64
FunctionEnd

Section "BirdCull and Lightroom Classic plug-in"
    SectionIn RO
    SetShellVarContext current
    SetOutPath "$INSTDIR"
    File "LICENSE"
    File "ThirdPartyModels.txt"
    File "GPL-3.0.txt"
    File "/oname=安装与使用说明.txt" "README-Windows.txt"
    File "/oname=Windows安装与Lightroom插件加载图解.pdf" "Windows-Lightroom-Guide.pdf"
    InitPluginsDir
    SetOutPath "$PLUGINSDIR\installer"
    File "Install.ps1"
    File "OpenBirdCull.ps1"
    File /r "payload"

    ClearErrors
    ${DisableX64FSRedirection}
    ExecWait '"${PowerShell}" -NoProfile -ExecutionPolicy Bypass -File "$PLUGINSDIR\installer\Install.ps1" -NoLaunch' $0
    ${EnableX64FSRedirection}
    ${If} ${Errors}
    ${OrIf} $0 != 0
        MessageBox MB_ICONSTOP "BirdCull setup failed. See $LOCALAPPDATA\BirdCull\logs\install.log." /SD IDOK
        SetErrorLevel 1
        Quit
    ${EndIf}

    CreateShortCut "$SMPROGRAMS\BirdCull.lnk" "${PowerShell}" '${LaunchArgs}'
    CreateShortCut "$SMPROGRAMS\BirdCull 使用说明（图文）.lnk" "$INSTDIR\Windows安装与Lightroom插件加载图解.pdf"
    SetOutPath "$INSTDIR"
    File "Uninstall.ps1"
    WriteUninstaller "$INSTDIR\Uninstall.exe"
    WriteRegStr HKCU "${UninstallKey}" "DisplayName" "BirdCull"
    WriteRegStr HKCU "${UninstallKey}" "DisplayVersion" "${BirdCullVersion}"
    WriteRegStr HKCU "${UninstallKey}" "UninstallString" '"$INSTDIR\Uninstall.exe"'
SectionEnd

Section "Start BirdCull at sign-in"
    CreateShortCut "$SMSTARTUP\BirdCull.lnk" "${PowerShell}" '${LaunchArgs} -Background'
SectionEnd

Function un.onInit
    SetShellVarContext current
    SetRegView 64
    MessageBox MB_OKCANCEL|MB_ICONQUESTION "卸载将停止 BirdCull 后台引擎，并删除运行环境、模型、日志和 Lightroom Classic 插件。$\r$\n已写入 Lightroom 目录的星级、旗标和关键词会保留。$\r$\n$\r$\n请先退出 Lightroom Classic，然后点「确定」继续。" /SD IDOK IDOK +2
        Abort
FunctionEnd

Section "Uninstall"
    ${DisableX64FSRedirection}
    ExecWait '"${PowerShell}" -NoProfile -ExecutionPolicy Bypass -File "$INSTDIR\Uninstall.ps1"'
    ${EnableX64FSRedirection}
    Delete "$SMPROGRAMS\BirdCull.lnk"
    Delete "$SMPROGRAMS\BirdCull 使用说明（图文）.lnk"
    Delete "$SMSTARTUP\BirdCull.lnk"
    DeleteRegKey HKCU "${UninstallKey}"
    Delete "$INSTDIR\Install.ps1"
    Delete "$INSTDIR\OpenBirdCull.ps1"
    Delete "$INSTDIR\README.md"
    Delete "$INSTDIR\安装与使用说明.txt"
    Delete "$INSTDIR\Windows安装与Lightroom插件加载图解.pdf"
    Delete "$INSTDIR\LICENSE"
    Delete "$INSTDIR\ThirdPartyModels.txt"
    Delete "$INSTDIR\GPL-3.0.txt"
    RMDir /r "$INSTDIR\payload"
    Delete "$INSTDIR\Uninstall.ps1"
    Delete "$INSTDIR\Uninstall.exe"
    RMDir "$INSTDIR"
    ; Runtimes, models (including any downloaded deep-mode model), logs and settings.
    RMDir /r "$LOCALAPPDATA\BirdCull"
SectionEnd
