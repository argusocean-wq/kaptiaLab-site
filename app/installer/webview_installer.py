# Test artifact builds are uploaded only to Actions and are not published as releases.
"""PyWebView bootstrapper with pinned-payload verification."""
from __future__ import annotations
import ctypes,hashlib,json,locale,os,re,shutil,subprocess,sys,threading,zipfile
from pathlib import Path
import webview
REPO_ROOT=Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:sys.path.insert(0,str(REPO_ROOT))
HTML_PATH=Path(getattr(sys,"_MEIPASS",REPO_ROOT))/"ui"/"web"/"installer.html"
from installer.hardware_profile import detect_hardware
from installer.app_icon import ensure_app_icon
from scripts.kaptia_locale import get_language, set_language
from scripts.no_window import no_window_kwargs
from installer.windows_dependencies import ensure_github_cli, ensure_vcredist, ensure_webview2_runtime, get_webview2_runtime_version, probe_github_cli, probe_missing_python_distributions
from scripts.environment_preflight import format_preflight_lines, run_preflight
from scripts.gpu_driver import ensure_gpu_drivers
from scripts.kaptia_runtime_config import clear_legacy_model_default
try:
 from installer.build_info import BUILD_NUMBER, BUILD_TAG, SOURCE_COMMIT, SOURCE_SHA256
except ImportError:
 BUILD_NUMBER, BUILD_TAG, SOURCE_COMMIT, SOURCE_SHA256 = 0, "development", "", ""
ROOT=Path(os.environ.get("LOCALAPPDATA",str(Path.home())))/"Kaptia"
EULA_VERSION="2026-12-17-draft"
PAYLOAD_ROOT=Path(getattr(sys,"_MEIPASS",REPO_ROOT))/"payload"
EMBEDDED_CORE_ZIP=PAYLOAD_ROOT/"kaptia-core-source.zip"
def _create_app_shortcuts(pythonw: Path, app_dir: Path, icon_path: Path, create_desktop: bool = True):
    """Create branded per-user Desktop and Start Menu shortcuts on Windows."""
    if os.name != "nt":
        return False
    if not icon_path.is_file():
        raise FileNotFoundError(f"Local AI Agent application icon is missing: {icon_path}")
    powershell = shutil.which("powershell.exe") or shutil.which("powershell")
    if not powershell:
        raise RuntimeError("找不到 PowerShell，無法建立 Local AI Agent 捷徑。")
    payload = json.dumps({
        "target": str(pythonw.resolve()),
        "script": str((app_dir / "scripts" / "kaptia_webview.py").resolve()),
        "working": str(app_dir.resolve()),
        "icon": str(icon_path.resolve()),
        "create_desktop": bool(create_desktop),
    }, ensure_ascii=False).encode("utf-8")
    payload_b64 = __import__("base64").b64encode(payload).decode("ascii")
    script = r"""
$raw = [Convert]::FromBase64String('__PAYLOAD__')
$cfg = [Text.Encoding]::UTF8.GetString($raw) | ConvertFrom-Json
$shell = New-Object -ComObject WScript.Shell
$desktop = [Environment]::GetFolderPath('Desktop')
$programs = Join-Path $env:APPDATA 'Microsoft\Windows\Start Menu\Programs'
New-Item -ItemType Directory -Force -Path $programs | Out-Null
$folders = @($programs)
if ($cfg.create_desktop) { $folders = @($desktop, $programs) }
foreach ($folder in $folders) {
  $shortcut = $shell.CreateShortcut((Join-Path $folder 'Local AI Agent.lnk'))
  $shortcut.TargetPath = $cfg.target
  $shortcut.Arguments = '"' + $cfg.script + '"'
  $shortcut.WorkingDirectory = $cfg.working
  $shortcut.IconLocation = $cfg.icon + ',0'
  $shortcut.Description = 'Local AI Agent Personal Assistant'
  $shortcut.Save()
}
""".replace("__PAYLOAD__", payload_b64)
    encoded = __import__("base64").b64encode(script.encode("utf-16le")).decode("ascii")
    result = subprocess.run(
        [powershell, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-EncodedCommand", encoded],
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30,
        **no_window_kwargs(),
    )
    if result.returncode:
        detail = (result.stderr or result.stdout or "").strip()
        raise RuntimeError("建立 Local AI Agent 捷徑失敗：" + detail[-1200:])
    return True


def _python_candidates():
 candidates=[]
 launcher=shutil.which('py')
 if launcher:
  for version in ('3.11','3.10'):candidates.append([launcher,'-'+version])
 for name in ('python.exe','python3.exe','python','python3'):
  found=shutil.which(name)
  if found:candidates.append([found])
 local=Path(os.environ.get('LOCALAPPDATA',str(Path.home())))
 for base in (local/'Programs'/'Python',Path(os.environ.get('ProgramFiles',r'C:\Program Files'))):
  for version in ('Python311','Python310'):
   exe=base/version/'python.exe'
   if exe.is_file():candidates.append([str(exe)])
 valid=[];seen=set()
 for cmd in candidates:
  key=tuple(cmd)
  if key in seen:continue
  seen.add(key)
  try:
   q=subprocess.run(cmd+['--version'],capture_output=True,text=True,timeout=8,**no_window_kwargs())
   if q.returncode==0 and re.search(r'Python 3\.(10|11)\.',q.stdout+q.stderr):
    arch=subprocess.run(cmd+['-c',"import struct;print(struct.calcsize('P')*8)"],capture_output=True,text=True,timeout=8,**no_window_kwargs())
    if arch.returncode==0 and arch.stdout.strip()=='64':valid.append(cmd)
  except Exception:pass
 return valid
def _extract_embedded_core(root: Path):
    """Verify and safely extract the core archive embedded in this Setup executable."""
    commit = str(SOURCE_COMMIT or "").lower()
    expected = str(SOURCE_SHA256 or "").lower()
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise RuntimeError("Setup 缺少有效的核心 commit metadata。")
    if not re.fullmatch(r"[0-9a-f]{64}", expected):
        raise RuntimeError("Setup 缺少有效的核心 SHA-256 metadata。")
    if not EMBEDDED_CORE_ZIP.is_file():
        raise RuntimeError("Setup 內未包含核心套件；請重新下載完整安裝程式。")
    if EMBEDDED_CORE_ZIP.stat().st_size > 2 * 1024 * 1024 * 1024:
        raise RuntimeError("內嵌核心套件超過 2 GiB 安全限制。")

    digest = hashlib.sha256()
    with EMBEDDED_CORE_ZIP.open("rb") as source_file:
        for block in iter(lambda: source_file.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != expected:
        raise RuntimeError("內嵌核心 SHA-256 不符，已停止安裝。")

    prefix = f"kaptiaLab-core-{commit}"
    root.mkdir(parents=True, exist_ok=True)
    staging = root / (".core-extract-" + commit)
    target = root / prefix
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True, exist_ok=True)
    try:
        with zipfile.ZipFile(EMBEDDED_CORE_ZIP) as archive:
            if archive.testzip():
                raise RuntimeError("核心 ZIP CRC 驗證失敗。")
            infos = archive.infolist()
            if not infos or len(infos) > 20000:
                raise RuntimeError("核心 ZIP 檔案數量不符合安全限制。")
            expanded = sum(item.file_size for item in infos)
            if expanded > 8 * 1024 * 1024 * 1024:
                raise RuntimeError("核心 ZIP 解壓縮容量超過 8 GiB。")
            resolved = staging.resolve()
            for item in infos:
                name = item.filename.replace("\\", "/")
                parts = name.split("/")
                if not name or name.startswith("/") or re.match(r"^[A-Za-z]:", name):
                    raise RuntimeError("核心 ZIP 含不安全路徑：" + item.filename)
                if any(part in (".", "..") for part in parts):
                    raise RuntimeError("核心 ZIP 路徑越界：" + item.filename)
                if any(part == "" for part in parts[:-1]):
                    raise RuntimeError("核心 ZIP 含不安全路徑：" + item.filename)
                destination = (staging / name).resolve()
                if destination != resolved and resolved not in destination.parents:
                    raise RuntimeError("核心 ZIP 路徑越界：" + item.filename)
                mode = (item.external_attr >> 16) & 0o170000
                if mode == 0o120000 or mode not in (0, 0o100000, 0o040000):
                    raise RuntimeError("核心 ZIP 含 symbolic link 或特殊檔案。")
            archive.extractall(staging)

        source = staging / prefix
        if not (source / "README.md").is_file() or not (source / "scripts" / "chat.py").is_file():
            raise RuntimeError("核心 ZIP 結構不完整。")
        if target.exists():
            shutil.rmtree(target)
        source.rename(target)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    shutil.rmtree(staging, ignore_errors=True)
    manifest = {
        "schema": 1,
        "build_number": int(BUILD_NUMBER),
        "tag": str(BUILD_TAG),
        "source_commit": commit,
        "core": {"sha256": expected},
    }
    return target, manifest

def _winget_path():
 found=shutil.which('winget')
 if found:return found
 candidate=Path(os.environ.get('LOCALAPPDATA',str(Path.home())))/'Microsoft'/'WindowsApps'/'winget.exe'
 return str(candidate) if candidate.is_file() else None

class InstallerAPI:
 def __init__(self): self.lock=threading.RLock();self.busy=False;self.language="zh-TW";self.hardware=None;self.create_desktop_shortcut=True;self.eula_accepted=False
 def _js(self,d):
  try:
   if webview.windows:webview.windows[0].evaluate_js("update("+json.dumps(d,ensure_ascii=False)+")")
  except Exception:pass
 def _update(self,status=None,detail=None,phase=None,progress=None,busy=True,log=None,done=None):
  d={"busy":busy}
  for k,v in (("status",status),("detail",detail),("phase",phase),("progress",progress),("log",log),("done",done)):
   if v is not None:d[k]=v
  if busy:d["thinking"]=status or "Local AI Agent 正在處理…"
  self._js(d)
 def system_language(self):
  """Resolve the Windows user locale to one of Local AI Agent's supported UI languages."""
  candidates=[]
  if os.name=="nt":
   try:
    buffer=ctypes.create_unicode_buffer(85)
    if ctypes.windll.kernel32.GetUserDefaultLocaleName(buffer,85):
     candidates.append(buffer.value)
   except Exception:pass
  try:
   candidates.extend([locale.getlocale()[0] or "",os.environ.get("LANG","")])
  except Exception:pass
  language="en"
  for value in candidates:
   tag=str(value).replace("_","-").lower()
   if tag.startswith("zh"):
    language="zh-CN" if tag in ("zh-cn","zh-sg") else "zh-TW"
    break
   if tag.startswith("ja"):language="ja";break
   if tag.startswith("ko"):language="ko";break
   if tag.startswith("en"):language="en";break
  labels={"zh-TW":"繁體中文","zh-CN":"简体中文","en":"English","ja":"日本語","ko":"한국어"}
  return {"language":language,"label":labels[language]}
 def python_status(self):
  found=_python_candidates()
  return {'installed':bool(found),'version':'Python 3.10 / 3.11 已就緒' if found else '未找到 Python 3.10 / 3.11','can_auto_install':bool(_winget_path())}
 def install_python(self):
  with self.lock:
   if self.busy:return {'ok':False,'error':'安裝程序已在執行'}
   self.busy=True
  threading.Thread(target=self._install_python_worker,daemon=True).start()
  return {'ok':True}
 def _install_python_worker(self):
  try:
   if _python_candidates():
    with self.lock:self.busy=False
    self._js({'pythonReady':True,'log':'已找到相容的 Python，略過下載。'});return
   winget=_winget_path()
   if not winget:raise RuntimeError('此電腦未提供 winget。請更新 Microsoft App Installer，或從 python.org 安裝 Python 3.11 x64 後重新開啟 Setup。')
   self._js({'status':'正在安裝 Python 3.11…','phase':'PYTHON','thinking':'正在透過 Windows 套件管理員安裝 Python 3.11…','busy':True,'log':'winget install Python.Python.3.11（使用者範圍、靜默安裝）'})
   cmd=[winget,'install','--id','Python.Python.3.11','--exact','--scope','user','--silent','--accept-package-agreements','--accept-source-agreements','--disable-interactivity']
   proc=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace',**no_window_kwargs())
   try:output,_=proc.communicate(timeout=900)
   except subprocess.TimeoutExpired:proc.kill();proc.communicate();raise RuntimeError('Python 安裝逾時（15 分鐘）。請確認網路及 Windows 套件管理員狀態。')
   for line in (output or '').splitlines():self._js({'log':line.rstrip()})
   code=proc.returncode
   if code not in (0,3010):raise RuntimeError(f'winget 安裝 Python 失敗（exit code {code}）。')
   if not _python_candidates():raise RuntimeError('安裝程序已結束，但仍找不到 Python 3.10 / 3.11。請重新啟動 Windows 後再試。')
   with self.lock:self.busy=False
   self._js({'pythonReady':True,'status':'Python 安裝完成','detail':'已偵測到相容的 Python 版本，可以開始安裝 Local AI Agent。','phase':'PYTHON READY','busy':False,'log':'Python 3.11 已安裝並通過版本檢查。'})
  except Exception as e:self._js({'pythonError':f'{type(e).__name__}: {e}','status':'Python 安裝未完成','phase':'PYTHON ERROR','busy':False,'log':f'{type(e).__name__}: {e}'})
  finally:
   with self.lock:self.busy=False
 def scan_hardware(self):
  try:
   self.hardware=detect_hardware();r=self.hardware
   gpu=", ".join(f"{g.get('name')} ({g.get('vram_mb') or '?'} MB)" for g in r.gpus) or "GPU telemetry unavailable"
   return {"summary":f"{r.os_name} · {r.architecture} · {r.cpu_logical_cores} CPU threads · RAM {r.ram_total_gb} GB · {gpu} · {r.profile_label}"}
  except Exception as e:return {"summary":f"掃描失敗，使用安全預設：{type(e).__name__}: {e}"}
 def eula_status(self):
  accepted=False
  try:
   data=json.loads((ROOT/"settings.json").read_text(encoding="utf-8"))
   accepted=isinstance(data,dict) and data.get("eula_accepted_version")==EULA_VERSION
  except (OSError,ValueError):accepted=False
  return {"version":EULA_VERSION,"accepted":accepted}
 def start_install(self,create_desktop_shortcut=True,eula_accepted=False):
  # EULA gate: fresh installs must agree in the UI; updates that already
  # accepted the same EULA version are not asked again.
  if not (eula_accepted or self.eula_status()["accepted"]):
   return {"ok":False,"error":"尚未同意 EULA 授權合約，無法安裝。"}
  self.eula_accepted=bool(eula_accepted)
  with self.lock:
   if self.busy:return {"ok":False,"error":"安裝程序已在執行"}
   self.busy=True
  self.language=self.system_language()["language"]
  self.create_desktop_shortcut=bool(create_desktop_shortcut)
  os.environ["KAPTIA_LANG"]=self.language
  try:set_language(self.language)
  except Exception:pass
  threading.Thread(target=self._install,daemon=True).start();return {"ok":True}
 def _run(self,cmd,cwd,phase,label):
  self._update(label,phase=phase,log="$ "+" ".join(map(str,cmd)))
  p=subprocess.Popen(cmd,cwd=str(cwd),stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding="utf-8",errors="replace",bufsize=1,**no_window_kwargs())
  for line in p.stdout:self._js({"log":line.rstrip()})
  code=p.wait()
  if code:raise RuntimeError(f"{label} 失敗（exit code {code}）")
 def _ensure_python_dependencies(self,python_executable,app):
  missing=probe_missing_python_distributions(python_executable,app)
  if missing:
   self._update("偵測到缺少的執行依賴，正在自動補裝…",phase="DEPENDENCIES",progress=43)
   self._run([str(python_executable),"-m","pip","install",*missing],app,"DEPENDENCIES","自動補裝缺少的 Python 依賴")
   missing=probe_missing_python_distributions(python_executable,app)
   if missing:raise RuntimeError("依賴補裝後仍有缺少的模組："+", ".join(missing))
   self._js({"log":"缺少的 Python 依賴已自動補裝並重新檢查。"})
  smoke="import webview, clr, winotify, pywinauto; print('Local AI Agent runtime imports: PASS')"
  result=subprocess.run([str(python_executable),"-c",smoke],cwd=str(app),capture_output=True,text=True,encoding="utf-8",errors="replace",timeout=180,check=False,**no_window_kwargs())
  if result.returncode:
   detail=(result.stderr or result.stdout or "").strip()[-2500:]
   raise RuntimeError("必要依賴已安裝，但執行時載入檢查失敗："+detail)
  self._run([str(python_executable),"-m","pip","check"],app,"DEPENDENCIES","驗證 Python 依賴版本一致性")
 def _install(self):
  try:
   ROOT.mkdir(parents=True,exist_ok=True)
   self._update("正在進行環境自檢查…",phase="PREFLIGHT",progress=2)
   candidates=_python_candidates()
   preflight=run_preflight(install_root=ROOT,python_ready=bool(candidates),python_detail="已就緒。" if candidates else "未找到相容版本；請先透過 Setup 安裝 Python 3.11。",webview2_version=get_webview2_runtime_version() or "",github_cli_present=probe_github_cli() is not None)
   for line in format_preflight_lines(preflight):self._js({"log":line})
   self.preflight=preflight
   try:(ROOT/"preflight-report.json").write_text(json.dumps(preflight,ensure_ascii=False,indent=2),encoding="utf-8")
   except Exception:pass
   if not preflight["ok_to_install"]:
    raise RuntimeError("環境自檢查未通過，已停止安裝："+"；".join(f"{c['label']}：{c['detail']}" for c in preflight["blocking"]))
   if any(c["id"]=="vcredist" for c in preflight["auto_fix"]):
    self._update("正在補齊 VC++ Redistributable…",phase="PREFLIGHT",progress=4)
    result=ensure_vcredist(_winget_path(),output_callback=lambda line:self._js({"log":line}))
    self._js({"log":"VC++ Redistributable 已補齊並複查通過："+result["version"]})
   # Forced GPU driver: a detected GPU with a missing/broken/outdated
   # driver gets the vendor's official driver now (UAC prompt is the
   # system's); no physical GPU skips as CPU mode.  Failure warns with the
   # official page and never silently fails the LAA install.
   self._update("正在檢查顯卡驅動…",phase="GPU_DRIVER",progress=5)
   try:
    gpu_driver=ensure_gpu_drivers(_winget_path(),output_callback=lambda line:self._js({"log":line}),download_dir=ROOT/"dependencies"/"gpu-drivers")
    self.gpu_driver=gpu_driver
    try:(ROOT/"gpu-driver-report.json").write_text(json.dumps(gpu_driver,ensure_ascii=False,indent=2,default=str),encoding="utf-8")
    except Exception:pass
    for r in gpu_driver.get("results",[]):
     if not r.get("ok"):self._js({"log":"警告："+r["vendor"]+" 驅動未完成，LAA 繼續安裝；可重新執行 Setup 重試。"+r.get("reason","")})
   except Exception as gpu_error:
    self._js({"log":"警告：顯卡驅動檢查未完成，LAA 繼續安裝："+str(gpu_error)})
   self._update("正在驗證核心套件…",phase="VERIFY",progress=5)
   source,core_manifest=_extract_embedded_core(ROOT)
   app=ROOT/"app";shutil.rmtree(app,ignore_errors=True);source.rename(app)
   self._update("正在尋找 Python 3.10 / 3.11…",phase="RUNTIME",progress=10)
   candidates=candidates or _python_candidates()
   py=candidates[0] if candidates else None
   if py is None:raise RuntimeError('找不到 Python 3.10 / 3.11。請重新開啟 Setup，選擇安裝 Python，或從 python.org 安裝後重試。')
   arch=subprocess.run(py+['-c',"import struct;print(struct.calcsize('P')*8)"],capture_output=True,text=True,timeout=10,**no_window_kwargs())
   if arch.returncode!=0 or arch.stdout.strip()!='64':raise RuntimeError('目前 Python 不是 64 位元版本，請安裝 Python 3.11 x64。')
   venv=ROOT/".venv";vp=venv/"Scripts"/"python.exe"
   if not vp.is_file():self._run(py+["-m","venv",str(venv)],app,"ENVIRONMENT","建立獨立 Python 環境")
   self._update("正在安裝本機執行環境…",phase="DEPENDENCIES",progress=18)
   self._run([str(vp),"-m","pip","install","--upgrade","pip"],app,"DEPENDENCIES","更新 pip")
   # LAA's own inference engine ships with the app; Setup downloads no
   # external inference engine.
   self._js({"log":"LAA 自研推論引擎已內建，不需下載外部引擎。"})
   self._run([str(vp),"-m","pip","install","-r",str(app/"requirements.txt")],app,"DEPENDENCIES","安裝 AI 助手執行環境")
   self._ensure_python_dependencies(vp,app)
   # LAA's own C inference core: build it here if a compiler exists.
   # Failure never blocks install; the engine falls back to Python.
   self._update("正在建置 C 推論核心…",phase="NATIVE_CORE",progress=52)
   try:
    core_build=subprocess.run([str(vp),str(app/"native"/"build_core.py"),"--soft"],cwd=app,capture_output=True,text=True,timeout=600,check=False,**no_window_kwargs())
    for line in (core_build.stdout or "").splitlines():self._js({"log":line})
    if core_build.returncode:self._js({"log":"C 核心建置未完成，引擎將使用 Python 路徑（不影響安裝）。"})
   except Exception as core_error:
    self._js({"log":"C 核心建置未完成，引擎將使用 Python 路徑（不影響安裝）："+str(core_error)})
   self._update("正在檢查 Microsoft Edge WebView2…",phase="WEBVIEW2",progress=50)
   webview_version=ensure_webview2_runtime(app/"installer"/"assets"/"MicrosoftEdgeWebview2Setup.exe")
   self._js({"log":"Microsoft Edge WebView2 Runtime 已就緒："+webview_version})

   # GitHub CLI is a companion utility, not a required Local AI Agent runtime dependency.
   # Do not block the core installation if WinGet or the optional package is unavailable.
   self._update("正在檢查 GitHub CLI…",phase="GITHUB_CLI",progress=53)
   try:
    github_cli=ensure_github_cli(_winget_path(),output_callback=lambda line:self._js({"log":line}))
    if github_cli["status"]=="installed":
     self._js({"log":"GitHub CLI 已安裝並驗證："+github_cli["version"]})
    elif github_cli["status"]=="already-installed":
     self._js({"log":"偵測到 GitHub CLI 已安裝，略過重複安裝："+github_cli["version"]})
    else:
     self._js({"log":github_cli.get("reason","GitHub CLI 安裝已略過。")})
   except Exception as github_error:
    self._js({"log":"GitHub CLI 自動安裝未完成（不影響 Local AI Agent 安裝）："+str(github_error)})

   self._update("正在分析硬體…",phase="HARDWARE",progress=55)
   self.hardware=self.hardware or detect_hardware()
   (ROOT/"hardware-report.json").write_text(json.dumps(self.hardware.to_dict(),ensure_ascii=False,indent=2),encoding="utf-8")
   settings=ROOT/"settings.json"
   try:
    settings_data=json.loads(settings.read_text(encoding="utf-8")) if settings.exists() else {}
    if not isinstance(settings_data,dict):settings_data={}
   except (OSError,ValueError) as exc:
    raise RuntimeError("既有 Local AI Agent 設定檔無法讀取，為避免覆寫使用者設定已停止安裝。") from exc
   if clear_legacy_model_default(settings_data):
    self._js({"log":"已移除舊版隱含 Qwen3-8B 預設；保留其他使用者設定。"})
   settings_data.setdefault("model_id","")
   settings_data.setdefault("quantization","4bit")
   settings_data.setdefault("auto_updates",True)
   settings_data["eula_accepted_version"]=EULA_VERSION
   from datetime import datetime as _dt
   settings_data["eula_accepted_at"]=_dt.now().astimezone().isoformat()
   settings_tmp=settings.with_suffix(".tmp")
   settings_tmp.write_text(json.dumps(settings_data,ensure_ascii=False,indent=2),encoding="utf-8")
   settings_tmp.replace(settings)
   from datetime import datetime
   (ROOT/"version.json").write_text(json.dumps({"build_number":core_manifest["build_number"],"build_tag":core_manifest["tag"],"source_commit":core_manifest["source_commit"],"installed_at":datetime.now().astimezone().isoformat()},ensure_ascii=False,indent=2),encoding="utf-8")
   try:subprocess.run([str(vp),str(app/"scripts"/"kaptia_context_menu.py"),"--install-menu"],cwd=app,capture_output=True,text=True,timeout=20,**no_window_kwargs())
   except Exception as e:self._js({"log":"右鍵選單註冊未完成："+str(e)})
   env=os.environ.copy();env.pop("KAPTIA_SCRATCH_CHECKPOINT",None);env.pop("KAPTIA_MODEL_ID",None)
   env.update({"HF_HOME":str(ROOT/"model-cache"),"KAPTIA_LANG":self.language,"KAPTIA_QUANTIZATION":str(settings_data.get("quantization","4bit")),"KAPTIA_PROVIDER":"local"})
   configured_model=str(settings_data.get("model_id") or "").strip()
   if configured_model:env["KAPTIA_MODEL_ID"]=configured_model
   # Create branded Desktop and Start Menu shortcuts. Regenerate the icon
   # from code first so shortcuts never point at a stale committed binary.
   try:
    icon_path=app/"installer"/"assets"/"kaptialab.ico"
    ensure_app_icon(icon_path)
    gui=vp.with_name("pythonw.exe");gui=gui if gui.exists() else vp
    _create_app_shortcuts(gui,app,icon_path,self.create_desktop_shortcut)
    self._js({"log":("已建立 Local AI Agent 桌面捷徑" if self.create_desktop_shortcut else "依使用者選擇略過桌面捷徑")+"；開始功能表捷徑已建立，並套用品牌圖標。"})
   except Exception as e:self._js({"log":"Local AI Agent 捷徑建立未完成："+str(e)})
   # Register a per-user scheduled update check only when the saved preference allows it.
   try:
    saved=json.loads(settings.read_text(encoding="utf-8"))
    updater=app/"scripts"/"kaptia_update.py"
    if saved.get("auto_updates",True) is not False:
     gui=vp.with_name("pythonw.exe");gui=gui if gui.exists() else vp
     task_cmd=f'"{gui}" "{updater}"'
     task=subprocess.run(["schtasks.exe","/Create","/SC","HOURLY","/MO","6","/TN","KaptiaLabUpdateCheck","/TR",task_cmd,"/F"],capture_output=True,text=True,timeout=30,**no_window_kwargs())
     if task.returncode!=0:self._js({"log":"自動更新排程未建立："+(task.stderr or task.stdout).strip()})
     else:self._js({"log":"已建立每 6 小時自動更新檢查。"})
    else:
     subprocess.run(["schtasks.exe","/Delete","/TN","KaptiaLabUpdateCheck","/F"],capture_output=True,text=True,timeout=30,**no_window_kwargs())
     self._js({"log":"使用者已關閉自動更新，不建立背景排程。"})
   except Exception as e:self._js({"log":"自動更新排程設定未完成："+str(e)})
   self._update("安裝完成",detail="Local AI Agent 已安裝。到「設定 → 本機模型」選一個模型，就會自動下載並可直接聊天。",phase="COMPLETE",progress=100,busy=False,done="安裝完成")
   gui=vp.with_name("pythonw.exe");gui=gui if gui.exists() else vp
   subprocess.Popen([str(gui),str(app/"scripts"/"kaptia_webview.py")],cwd=app,env=env,**no_window_kwargs())
  except Exception as e:self._update("安裝失敗",detail=f"{type(e).__name__}: {e}",phase="ERROR",busy=False,log=f"{type(e).__name__}: {e}",done="安裝失敗；請檢查錯誤日誌")
  finally:
   with self.lock:self.busy=False
def main():
 if os.name=="nt":
  try:
   ensure_webview2_runtime(REPO_ROOT/"installer"/"assets"/"MicrosoftEdgeWebview2Setup.exe")
  except Exception as exc:
   message=f"Local AI Agent 無法準備 Microsoft Edge WebView2 Runtime。\n\n{type(exc).__name__}: {exc}\n\n請確認網路連線及 Windows 更新服務後重新執行 Setup。"
   try:ctypes.windll.user32.MessageBoxW(0,message,"Local AI Agent Setup - 必要元件安裝失敗",0x10)
   except Exception:pass
   raise
 api=InstallerAPI()
 webview.create_window("Local AI Agent Setup",str(HTML_PATH),js_api=api,width=960,height=720,min_size=(760,600),background_color="#1b1d1e")
 if os.name=="nt":webview.start(debug=False,gui="edgechromium")
 else:webview.start(debug=False)
if __name__=="__main__":main()
