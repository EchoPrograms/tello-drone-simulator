// Portable console launcher. Forward the original arguments verbatim.
typedef unsigned short WCHAR;
typedef unsigned long DWORD;
typedef void *HANDLE;
typedef struct {
    DWORD cb;
    WCHAR *reserved, *desktop, *title;
    DWORD x,y,width,height,cols,rows,fill,flags;
    unsigned short show, reserved_len;
    void *reserved_data;
    HANDLE in,out,err;
} StartupInfo;
typedef struct { HANDLE process, thread; DWORD pid, tid; } ProcessInfo;
__declspec(dllimport) DWORD GetModuleFileNameW(HANDLE,WCHAR*,DWORD);
__declspec(dllimport) WCHAR *GetCommandLineW(void);
__declspec(dllimport) int CreateProcessW(const WCHAR*,WCHAR*,void*,void*,int,DWORD,void*,const WCHAR*,StartupInfo*,ProcessInfo*);
__declspec(dllimport) DWORD WaitForSingleObject(HANDLE,DWORD);
__declspec(dllimport) int GetExitCodeProcess(HANDLE,DWORD*);
__declspec(dllimport) void ExitProcess(DWORD);

static WCHAR directory[32768],command[32768];
static StartupInfo startup;
static ProcessInfo child;
static unsigned length;

static void append(const WCHAR *text) {
    while (*text) {
        if (length >= 32767) ExitProcess(206);
        command[length++]=*text++;
    }
}

void start(void) {
    DWORD n=GetModuleFileNameW(0,directory,32768);
    if (!n || n>=32768) ExitProcess(206);
    while(n && directory[n-1]!='\\') --n;
    directory[n]=0;
    WCHAR *args=GetCommandLineW();
    int quoted=0;
    while (*args && (quoted || (*args!=' ' && *args!='\t'))) {
        if (*args=='"') quoted=!quoted;
        ++args;
    }
    append(L"\"");
    append(directory);
    append(L"runtime\\python.exe\" -EsBu -X utf8 \"");
    append(directory);
    append(L"src\\start.py\"");
    append(args);
    startup.cb=sizeof(startup);
    if(!CreateProcessW(0,command,0,0,1,0,0,0,&startup,&child)) ExitProcess(2);
    WaitForSingleObject(child.process,0xffffffff);
    DWORD status=1;
    GetExitCodeProcess(child.process,&status);
    ExitProcess(status);
}
