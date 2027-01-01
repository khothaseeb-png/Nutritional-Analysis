Option Explicit
Dim fso, sh, here
Set fso = CreateObject("Scripting.FileSystemObject")
here = fso.GetParentFolderName(WScript.ScriptFullName)
Set sh = CreateObject("WScript.Shell")
sh.CurrentDirectory = here
sh.Run """" & here & "\NutriScope.bat"" nopause", 0, False
Set sh = Nothing
Set fso = Nothing