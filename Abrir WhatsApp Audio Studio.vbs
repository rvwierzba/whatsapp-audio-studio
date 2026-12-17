Set fso = CreateObject("Scripting.FileSystemObject")
Set shell = CreateObject("WScript.Shell")
baseDir = fso.GetParentFolderName(WScript.ScriptFullName)
pythonw = baseDir & "\.venv\Scripts\pythonw.exe"
appScript = baseDir & "\app\app.py"
shell.CurrentDirectory = baseDir
shell.Run """" & pythonw & """ """ & appScript & """", 0, False
