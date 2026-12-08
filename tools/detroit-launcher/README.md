# Detroit DGI Launcher

A small Windows Forms program (one C# file, built with the .NET Framework compiler that ships with Windows) for
DGI - Detroit Graphical Improvements. It copies the mod's add-on files into the game folder, writes the mod settings
to `ReShade.ini`, reads the graphics card name from the registry to pick default settings, can patch the game exe's
70% resolution-scale minimum (Epic, or Steam Build 12158144; backup kept as `DetroitBecomeHuman_orig.exe`), and
starts the game. It makes no network connections. It asks to restart itself as administrator only when Windows
blocks writing to the game folder.

Build: run `build.cmd`. It writes `dist\Detroit DGI Launcher.exe`. Then put the built add-ons and AMD's DLLs in
`dist\mod\`, and the ray-tracing build of the effects add-on in `dist\mod\rt\` (see `DGI-README.md` at the top of
this branch).

- `patch-detroit-exe.ps1` and `Patch Detroit exe.cmd`: the same exe patch without the launcher.
- `package\`: the text files that ship in the release zip (install guide, licence, third-party notices, licences).
