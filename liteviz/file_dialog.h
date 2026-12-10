#pragma once
#include <filesystem>
#ifdef _WIN32
#include <windows.h>
#include <commdlg.h>
struct PlyDialogResult {std::filesystem::path path;DWORD error=0;};
// Optional standard Win32 hook permits deterministic dialog acceptance/cancellation tests.
inline PlyDialogResult openPlyFileDialog(HWND owner=nullptr,LPOFNHOOKPROC hook=nullptr,LPARAM user=0) {
    wchar_t file[32768]={};OPENFILENAMEW ofn{};ofn.lStructSize=sizeof(ofn);ofn.hwndOwner=owner;
    ofn.lpstrFilter=L"3DGS PLY Files (*.ply)\0*.ply\0All Files (*.*)\0*.*\0";
    ofn.lpstrFile=file;ofn.nMaxFile=32768;ofn.lpstrDefExt=L"ply";
    ofn.Flags=OFN_FILEMUSTEXIST|OFN_PATHMUSTEXIST|OFN_NOCHANGEDIR|OFN_EXPLORER;
    if(hook){ofn.Flags|=OFN_ENABLEHOOK;ofn.lpfnHook=hook;ofn.lCustData=user;}
    if(GetOpenFileNameW(&ofn))return {std::filesystem::path(file),0};
    return {{},CommDlgExtendedError()};
}
#endif
