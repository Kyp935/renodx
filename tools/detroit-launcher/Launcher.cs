// Detroit DGI Launcher
// Configures the Detroit: Become Human FSR/DLSS RenoDX mod, installs it, patches the
// Epic or Steam exe's 70% resolution-scale minimum and launches the game.
// Written for the C# compiler built into Windows (C# 5), so no newer syntax is used.

using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Drawing;
using System.Drawing.Drawing2D;
using System.IO;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Security.Principal;
using System.Text;
using System.Text.RegularExpressions;
using System.Windows.Forms;
using Microsoft.Win32;

[assembly: AssemblyTitle("Detroit DGI Launcher")]
[assembly: AssemblyVersion("1.0.3.0")]
// The exe's Windows version info (Properties > Details). A bare unsigned exe looks like many malware samples to
// virus scanners' machine-learning checks (Nexus quarantined 1.0.1 for such hits), so it says what it is (Dec 7 2026).
// Keep AssemblyFileVersion and AssemblyInformationalVersion equal to AssemblyVersion at each release.
[assembly: AssemblyFileVersion("1.0.3.0")]
[assembly: AssemblyInformationalVersion("1.0.3")]
[assembly: AssemblyProduct("DGI - Detroit Graphical Improvements")]
[assembly: AssemblyDescription("Detroit DGI Launcher: installs and sets up the DGI graphics mod for Detroit: Become Human")]
[assembly: AssemblyCompany("Kyp935")]
[assembly: AssemblyCopyright("Copyright (c) 2026 Kyp935. MIT License.")]

namespace DbhLauncher
{
    static class Program
    {
        [DllImport("user32.dll")]
        static extern bool SetProcessDPIAware();

        [STAThread]
        static void Main()
        {
            try { SetProcessDPIAware(); } catch (Exception) { }
            Application.EnableVisualStyles();
            Application.SetCompatibleTextRenderingDefault(false);
            // Dec 10 2026 review: an unexpected error shows a short message instead of the .NET crash box
            // (the launcher keeps no log of its own).
            Application.SetUnhandledExceptionMode(UnhandledExceptionMode.CatchException);
            Application.ThreadException += delegate(object sender, System.Threading.ThreadExceptionEventArgs e)
            {
                ShowUnexpectedError(e.Exception);
            };
            AppDomain.CurrentDomain.UnhandledException += delegate(object sender, UnhandledExceptionEventArgs e)
            {
                ShowUnexpectedError(e.ExceptionObject as Exception);
            };
            Application.Run(new MainForm());
        }

        static void ShowUnexpectedError(Exception ex)
        {
            try
            {
                MessageBox.Show("Something went wrong in the launcher:\n" + (ex != null ? ex.Message : "unknown error") +
                    "\n\nIf it keeps happening, report it with \"Make bug report\" (Game page).", "Detroit DGI Launcher",
                    MessageBoxButtons.OK, MessageBoxIcon.Warning);
            }
            catch (Exception) { }
        }
    }

    // Minimal INI reader/writer that only touches the one key it is asked to change.
    static class Ini
    {
        public static string Get(string path, string section, string key, string fallback)
        {
            // Dec 10 2026 review: read through the cache below. Loading the settings asked for ~80 keys and each
            // one read the whole file again; the file is now read once and again only when it changes.
            CachedFile file = Load(path);
            if (file == null) return fallback;
            string value;
            return file.Values.TryGetValue(section + "\n" + key, out value) ? value : fallback;
        }

        // Dec 10 2026 review: one parsed ini file. Kept until the file's time or size changes.
        public class CachedFile
        {
            public DateTime Time;
            public long Length;
            public string[] Lines;
            public Dictionary<string, string> Values;   // "section\nkey" -> value (the first one, as before)
        }

        static readonly Dictionary<string, CachedFile> cache = new Dictionary<string, CachedFile>(StringComparer.OrdinalIgnoreCase);

        // The file's lines and values, or null when it does not exist. Read with FileShare.ReadWrite, so it works
        // while ReShade has ReShade.ini open (File.ReadAllLines failed then).
        public static CachedFile Load(string path)
        {
            if (string.IsNullOrEmpty(path)) return null;
            FileInfo info = new FileInfo(path);
            if (!info.Exists) { lock (cache) cache.Remove(path); return null; }
            CachedFile hit;
            lock (cache)
            {
                if (cache.TryGetValue(path, out hit) && hit.Time == info.LastWriteTimeUtc && hit.Length == info.Length)
                    return hit;
            }
            List<string> lines = new List<string>();
            using (FileStream fs = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete))
            using (StreamReader reader = new StreamReader(fs))
            {
                string l;
                while ((l = reader.ReadLine()) != null) lines.Add(l);
            }
            CachedFile file = new CachedFile();
            file.Time = info.LastWriteTimeUtc;
            file.Length = info.Length;
            file.Lines = lines.ToArray();
            file.Values = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
            string section = null;
            foreach (string raw in file.Lines)
            {
                string line = raw.Trim();
                if (line.StartsWith("["))
                {
                    // Same rule as before: the header is the whole trimmed line, so "[a] ; note" matches no section.
                    section = (line.EndsWith("]") && line.Length >= 2) ? line.Substring(1, line.Length - 2) : null;
                    continue;
                }
                if (section == null) continue;
                int eq = line.IndexOf('=');
                if (eq <= 0) continue;
                string k = section + "\n" + line.Substring(0, eq).Trim();
                if (!file.Values.ContainsKey(k)) file.Values[k] = line.Substring(eq + 1).Trim();
            }
            lock (cache) cache[path] = file;
            return file;
        }

        // Called after the launcher writes the file, so the next read sees the new text even if the time and
        // size happen to match.
        public static void Forget(string path)
        {
            if (string.IsNullOrEmpty(path)) return;
            lock (cache) cache.Remove(path);
        }

        public static void Set(string path, string section, string key, string value)
        {
            SetMany(path, section, new string[][] { new string[] { key, value } });
        }

        // Sets several keys of one section with a single read and at most one write
        // (the result is the same as calling Set for each pair in order).
        public static void SetMany(string path, string section, IList<string[]> pairs)
        {
            List<string> lines = File.Exists(path)
                ? new List<string>(File.ReadAllLines(path))
                : new List<string>();
            bool changed = false;
            foreach (string[] pair in pairs)
            {
                if (Apply(lines, section, pair[0], pair[1])) changed = true;
            }
            if (changed) SafeWriteAllLines(path, lines.ToArray());
        }

        // Writes the whole file to a temporary file next to it and swaps it in, keeping the
        // previous version as <name>.dgi-bak (Dec 2 2026 code review: ReShade.ini was rewritten
        // in place, so a failed write could leave it cut off; it also holds ReShade's own settings).
        public static void SafeWriteAllLines(string path, string[] lines)
        {
            string temp = path + ".dgi-tmp";
            // Dec 8 2026 (code skim L9): flushed to the disk before the swap (a power cut must not leave a zero-filled file).
            using (var stream = new FileStream(temp, FileMode.Create, FileAccess.Write, FileShare.None))
            using (var writer = new StreamWriter(stream, new UTF8Encoding(false)))
            {
                foreach (string line in lines) writer.WriteLine(line);
                writer.Flush();
                stream.Flush(true);
            }
            try
            {
                if (File.Exists(path)) File.Replace(temp, path, path + ".dgi-bak", true);
                else File.Move(temp, path);
            }
            catch
            {
                try { File.Delete(temp); } catch { }
                throw;
            }
            finally
            {
                Forget(path);   // Dec 10 2026 review: the cached copy is stale now
            }
        }

        public static void SafeWriteAllText(string path, string text)
        {
            string temp = path + ".dgi-tmp";
            using (var stream = new FileStream(temp, FileMode.Create, FileAccess.Write, FileShare.None))
            using (var writer = new StreamWriter(stream, new UTF8Encoding(false)))
            {
                writer.Write(text);
                writer.Flush();
                stream.Flush(true);
            }
            try
            {
                if (File.Exists(path)) File.Replace(temp, path, path + ".dgi-bak", true);
                else File.Move(temp, path);
            }
            catch
            {
                try { File.Delete(temp); } catch { }
                throw;
            }
            finally
            {
                Forget(path);   // Dec 10 2026 review: the cached copy is stale now
            }
        }

        // Changes or adds one key in the in-memory lines. False = it already had that value.
        static bool Apply(List<string> lines, string section, string key, string value)
        {
            string header = "[" + section + "]";
            bool inside = false;
            int sectionStart = -1;
            int lastInSection = -1;
            for (int i = 0; i < lines.Count; i++)
            {
                string line = lines[i].Trim();
                if (line.StartsWith("["))
                {
                    inside = string.Equals(line, header, StringComparison.OrdinalIgnoreCase);
                    if (inside) { sectionStart = i; lastInSection = i; }
                    continue;
                }
                if (!inside) continue;
                if (line.Length > 0) lastInSection = i;
                int eq = line.IndexOf('=');
                if (eq > 0 && string.Equals(line.Substring(0, eq).Trim(), key, StringComparison.OrdinalIgnoreCase))
                {
                    if (line.Substring(eq + 1).Trim() == value) return false;
                    lines[i] = key + "=" + value;
                    return true;
                }
            }
            if (sectionStart >= 0)
            {
                lines.Insert(lastInSection + 1, key + "=" + value);
            }
            else
            {
                if (lines.Count > 0 && lines[lines.Count - 1].Trim().Length > 0) lines.Add("");
                lines.Add(header);
                lines.Add(key + "=" + value);
            }
            return true;
        }
    }

    static class IniClear
    {
        // Dec 10 2026 review: true when the file has a section whose name starts with the prefix (case-insensitive).
        public static bool HasSection(string path, string prefix)
        {
            Ini.CachedFile file = Ini.Load(path);
            if (file == null) return false;
            foreach (string raw in file.Lines)
            {
                string line = raw.Trim();
                if (line.StartsWith("[") && line.EndsWith("]") &&
                    line.Substring(1, line.Length - 2).StartsWith(prefix, StringComparison.OrdinalIgnoreCase))
                    return true;
            }
            return false;
        }

        // Deletes every section whose name starts with the prefix (case-insensitive).
        // Returns how many sections were removed; other sections are left untouched.
        public static int RemoveSections(string path, string prefix)
        {
            if (!File.Exists(path)) return 0;
            List<string> kept = new List<string>();
            bool skipping = false;
            int removed = 0;
            foreach (string raw in File.ReadAllLines(path))
            {
                string line = raw.Trim();
                if (line.StartsWith("[") && line.EndsWith("]"))
                {
                    string name = line.Substring(1, line.Length - 2);
                    skipping = name.StartsWith(prefix, StringComparison.OrdinalIgnoreCase);
                    if (skipping) { removed++; continue; }
                }
                if (!skipping) kept.Add(raw);
            }
            if (removed > 0) Ini.SafeWriteAllLines(path, kept.ToArray());
            return removed;
        }
    }

    enum ExeState { Missing, Unsupported, Original, Patched }

    // One game build the exe patch supports: where its "movss xmm0, [rip+disp32]" that loads the 0.7 minimum
    // is, and the 4-byte displacement before and after the patch (after = a 0.1 constant in .rdata).
    class ExeBuild
    {
        public string Name;
        public long Size;
        public long OpcodeOffset;
        public byte[] OriginalDisplacement;
        public byte[] LoweredDisplacement;
        public long DisplacementOffset { get { return OpcodeOffset + 4; } }
    }

    // A small zip writer for "Make bug report" (deflate from System.dll, so the build needs no new references).
    // Plain zip: no zip64, so every entry and the whole file stay under 4 GB (the bug report caps its parts).
    class SimpleZip : IDisposable
    {
        FileStream output;
        MemoryStream central = new MemoryStream();
        int count;
        static uint[] crcTable;

        public SimpleZip(string path)
        {
            output = new FileStream(path, FileMode.CreateNew, FileAccess.Write, FileShare.None);
        }

        static uint Crc32(byte[] data)
        {
            return Crc32Update(0xFFFFFFFFu, data, 0, data.Length) ^ 0xFFFFFFFFu;
        }

        // Dec 10 2026 review: the CRC worked out piece by piece, for entries streamed from a file.
        static uint Crc32Update(uint crc, byte[] data, int offset, int count)
        {
            if (crcTable == null)
            {
                uint[] t = new uint[256];
                for (uint i = 0; i < 256; i++)
                {
                    uint c = i;
                    for (int k = 0; k < 8; k++) c = (c & 1) != 0 ? 0xEDB88320u ^ (c >> 1) : c >> 1;
                    t[i] = c;
                }
                crcTable = t;
            }
            for (int i = offset; i < offset + count; i++) crc = crcTable[(crc ^ data[i]) & 0xFF] ^ (crc >> 8);
            return crc;
        }

        // Dec 10 2026 review: an entry written straight from files into the zip (deflated), so big crash dumps are
        // never held in memory whole. `write` is given a stream to write the entry's bytes into. The header's CRC
        // and sizes are filled in afterwards.
        public void AddStreamed(string name, DateTime when, Action<Stream> write)
        {
            byte[] nameBytes = Encoding.UTF8.GetBytes(name);
            if (when.Year < 1980) when = new DateTime(1980, 1, 1);
            int dosTime = (when.Hour << 11) | (when.Minute << 5) | (when.Second / 2);
            int dosDate = ((when.Year - 1980) << 9) | (when.Month << 5) | when.Day;
            uint offset = (uint)output.Position;

            U32(output, 0x04034b50); U16(output, 20); U16(output, 0x0800); U16(output, 8);
            U16(output, dosTime); U16(output, dosDate); U32(output, 0);
            U32(output, 0); U32(output, 0);
            U16(output, nameBytes.Length); U16(output, 0);
            output.Write(nameBytes, 0, nameBytes.Length);
            long dataStart = output.Position;

            CrcStream counter;
            using (System.IO.Compression.DeflateStream d = new System.IO.Compression.DeflateStream(
                       output, System.IO.Compression.CompressionMode.Compress, true))
            {
                counter = new CrcStream(d);
                write(counter);
            }
            long end = output.Position;
            uint packedSize = (uint)(end - dataStart);
            uint crc = counter.Crc ^ 0xFFFFFFFFu;
            uint size = (uint)counter.Length;
            output.Position = offset + 14;
            U32(output, crc); U32(output, packedSize); U32(output, size);
            output.Position = end;

            U32(central, 0x02014b50); U16(central, 20); U16(central, 20); U16(central, 0x0800); U16(central, 8);
            U16(central, dosTime); U16(central, dosDate); U32(central, crc);
            U32(central, packedSize); U32(central, size);
            U16(central, nameBytes.Length); U16(central, 0); U16(central, 0); U16(central, 0); U16(central, 0);
            U32(central, 0); U32(central, offset);
            central.Write(nameBytes, 0, nameBytes.Length);
            count++;
        }

        // Passes writes on to the deflater and keeps the CRC and the byte count of what went in.
        class CrcStream : Stream
        {
            readonly Stream inner;
            public uint Crc = 0xFFFFFFFFu;
            long written;
            public CrcStream(Stream inner) { this.inner = inner; }
            public override void Write(byte[] buffer, int offset, int count)
            {
                Crc = Crc32Update(Crc, buffer, offset, count);
                written += count;
                inner.Write(buffer, offset, count);
            }
            public override bool CanRead { get { return false; } }
            public override bool CanSeek { get { return false; } }
            public override bool CanWrite { get { return true; } }
            public override long Length { get { return written; } }
            public override long Position { get { return written; } set { throw new NotSupportedException(); } }
            public override void Flush() { }
            public override int Read(byte[] buffer, int offset, int count) { throw new NotSupportedException(); }
            public override long Seek(long offset, SeekOrigin origin) { throw new NotSupportedException(); }
            public override void SetLength(long value) { throw new NotSupportedException(); }
        }

        static void U16(Stream s, int v) { s.WriteByte((byte)v); s.WriteByte((byte)(v >> 8)); }
        static void U32(Stream s, uint v) { U16(s, (int)(v & 0xFFFF)); U16(s, (int)(v >> 16)); }

        public void Add(string name, byte[] data, DateTime when)
        {
            byte[] packed;
            using (MemoryStream ms = new MemoryStream())
            {
                using (System.IO.Compression.DeflateStream d = new System.IO.Compression.DeflateStream(
                           ms, System.IO.Compression.CompressionMode.Compress, true))
                    d.Write(data, 0, data.Length);
                packed = ms.ToArray();
            }
            int method = 8;
            if (packed.Length >= data.Length) { packed = data; method = 0; }   // already compressed: store it
            uint crc = Crc32(data);
            byte[] nameBytes = Encoding.UTF8.GetBytes(name);
            if (when.Year < 1980) when = new DateTime(1980, 1, 1);
            int dosTime = (when.Hour << 11) | (when.Minute << 5) | (when.Second / 2);
            int dosDate = ((when.Year - 1980) << 9) | (when.Month << 5) | when.Day;
            uint offset = (uint)output.Position;

            U32(output, 0x04034b50); U16(output, 20); U16(output, 0x0800); U16(output, method);
            U16(output, dosTime); U16(output, dosDate); U32(output, crc);
            U32(output, (uint)packed.Length); U32(output, (uint)data.Length);
            U16(output, nameBytes.Length); U16(output, 0);
            output.Write(nameBytes, 0, nameBytes.Length);
            output.Write(packed, 0, packed.Length);

            U32(central, 0x02014b50); U16(central, 20); U16(central, 20); U16(central, 0x0800); U16(central, method);
            U16(central, dosTime); U16(central, dosDate); U32(central, crc);
            U32(central, (uint)packed.Length); U32(central, (uint)data.Length);
            U16(central, nameBytes.Length); U16(central, 0); U16(central, 0); U16(central, 0); U16(central, 0);
            U32(central, 0); U32(central, offset);
            central.Write(nameBytes, 0, nameBytes.Length);
            count++;
        }

        public void Dispose()
        {
            if (output == null) return;
            uint start = (uint)output.Position;
            central.WriteTo(output);
            U32(output, 0x06054b50); U16(output, 0); U16(output, 0); U16(output, count); U16(output, count);
            U32(output, (uint)central.Length); U32(output, start); U16(output, 0);
            output.Dispose();
            output = null;
        }
    }

    // ====================================================================== theme
    // All colours live here. Controls read them at paint time, so changing the
    // accent or the surface style only needs Theme.Set(...) and a repaint.
    static class Theme
    {
        public static Color Bg, Sidebar, Card, CardBorder, Field, FieldHover, Text, Dim;
        public static Color Accent, AccentHover, AccentTint, AccentLight, OnAccent, Good, Warn, Bad;
        public static Color BgGlow, BgDeep, SidebarGlow;
        public static Control ContentRoot, SidebarRoot;   // the areas the two gradients span
        public static int Surface = 0;
        public static float Scale = 1f;

        public static readonly Color[] AccentChoices = new Color[] {
            Color.FromArgb(0x3B, 0x82, 0xF6), Color.FromArgb(0x14, 0xB8, 0xA6),
            Color.FromArgb(0x22, 0xC5, 0x5E), Color.FromArgb(0xF5, 0x9E, 0x0B),
            Color.FromArgb(0xF9, 0x73, 0x16), Color.FromArgb(0xEF, 0x44, 0x44),
            Color.FromArgb(0xEC, 0x48, 0x99), Color.FromArgb(0x8B, 0x5C, 0xF6)
        };
        public static readonly string[] SurfaceNames = new string[] { "Midnight", "Charcoal", "Black", "Light" };

        static Theme()
        {
            Set(0, AccentChoices[0]);
        }

        static Color C(int r, int g, int b)
        {
            return Color.FromArgb(r, g, b);
        }

        public static void Set(int surface, Color accent)
        {
            if (surface < 0 || surface > 3) surface = 0;
            Surface = surface;
            switch (surface)
            {
                case 1:
                    Bg = C(0x14, 0x14, 0x14); Sidebar = C(0x19, 0x19, 0x19); Card = C(0x1F, 0x1F, 0x1F);
                    CardBorder = C(0x2E, 0x2E, 0x2E); Field = C(0x2A, 0x2A, 0x2A); FieldHover = C(0x35, 0x35, 0x35);
                    break;
                case 2:
                    Bg = C(0x00, 0x00, 0x00); Sidebar = C(0x06, 0x06, 0x06); Card = C(0x0D, 0x0D, 0x0D);
                    CardBorder = C(0x24, 0x24, 0x24); Field = C(0x17, 0x17, 0x17); FieldHover = C(0x21, 0x21, 0x21);
                    break;
                case 3:
                    Bg = C(0xF3, 0xF5, 0xF9); Sidebar = C(0xE8, 0xEC, 0xF3); Card = C(0xFF, 0xFF, 0xFF);
                    CardBorder = C(0xD6, 0xDC, 0xE7); Field = C(0xEE, 0xF1, 0xF6); FieldHover = C(0xE0, 0xE6, 0xF0);
                    break;
                default:
                    Bg = C(0x0A, 0x0E, 0x18); Sidebar = C(0x0D, 0x12, 0x1F); Card = C(0x12, 0x18, 0x28);
                    CardBorder = C(0x20, 0x29, 0x3E); Field = C(0x1A, 0x22, 0x36); FieldHover = C(0x23, 0x2D, 0x46);
                    break;
            }
            bool light = surface == 3;
            Text = light ? C(0x1B, 0x22, 0x30) : C(0xE6, 0xE9, 0xF0);
            Dim = light ? C(0x5C, 0x67, 0x7D) : C(0x8B, 0x93, 0xA7);
            Good = light ? C(0x1E, 0x8E, 0x48) : C(0x2F, 0xB5, 0x5A);
            Warn = light ? C(0xB8, 0x66, 0x0E) : C(0xE0, 0x8A, 0x2B);
            Bad = light ? C(0xC8, 0x3A, 0x34) : C(0xE5, 0x53, 0x4B);
            Accent = accent;
            AccentHover = light ? Mix(accent, Color.Black, 0.85f) : Mix(accent, Color.White, 0.82f);
            AccentTint = Mix(accent, Card, light ? 0.14f : 0.22f);
            AccentLight = light ? Mix(accent, Color.Black, 0.72f) : Mix(accent, Color.White, 0.55f);
            BgGlow = Mix(accent, Bg, light ? 0.10f : 0.15f);
            BgDeep = light ? Mix(Bg, Color.Black, 0.95f) : Mix(Bg, Color.Black, 0.55f);
            SidebarGlow = Mix(accent, Sidebar, light ? 0.12f : 0.17f);
            double lum = 0.299 * accent.R + 0.587 * accent.G + 0.114 * accent.B;
            OnAccent = lum > 170 ? C(0x10, 0x14, 0x20) : Color.White;
        }

        // t = share of a (0..1); the result is always opaque.
        public static Color Mix(Color a, Color b, float t)
        {
            return Color.FromArgb(
                (int)Math.Round(a.R * t + b.R * (1f - t)),
                (int)Math.Round(a.G * t + b.G * (1f - t)),
                (int)Math.Round(a.B * t + b.B * (1f - t)));
        }

        public static int Px(int value)
        {
            return (int)Math.Round(value * Scale);
        }

        public static Color RoleColor(string role)
        {
            switch (role)
            {
                case "dim": return Dim;
                case "good": return Good;
                case "warn": return Warn;
                case "bad": return Bad;
                case "accent": return AccentLight;
                default: return Text;
            }
        }

        public static string Hex(Color c)
        {
            return c.R.ToString("X2") + c.G.ToString("X2") + c.B.ToString("X2");
        }

        public static bool TryParseHex(string text, out Color color)
        {
            color = Color.Empty;
            if (text == null) return false;
            text = text.Trim().TrimStart('#');
            int value;
            if (text.Length != 6 || !int.TryParse(text, System.Globalization.NumberStyles.HexNumber,
                System.Globalization.CultureInfo.InvariantCulture, out value)) return false;
            color = Color.FromArgb((value >> 16) & 255, (value >> 8) & 255, value & 255);
            return true;
        }
    }

    // ====================================================================== drawing helpers
    static class Gfx
    {
        public static GraphicsPath Round(Rectangle r, int radius)
        {
            int d = Math.Min(radius * 2, Math.Min(r.Width, r.Height));
            if (d < 2) d = 2;
            GraphicsPath p = new GraphicsPath();
            p.AddArc(r.X, r.Y, d, d, 180, 90);
            p.AddArc(r.X + r.Width - d, r.Y, d, d, 270, 90);
            p.AddArc(r.X + r.Width - d, r.Y + r.Height - d, d, d, 0, 90);
            p.AddArc(r.X, r.Y + r.Height - d, d, d, 90, 90);
            p.CloseFigure();
            return p;
        }

        // Fills and outlines a rounded rectangle. A colour with alpha 0 means "skip".
        public static void Fill(Graphics g, Rectangle r, int radius, Color fill, Color border)
        {
            if (r.Width < 2 || r.Height < 2) return;
            g.SmoothingMode = SmoothingMode.AntiAlias;
            using (GraphicsPath p = Round(r, radius))
            {
                if (fill.A > 0)
                    using (SolidBrush b = new SolidBrush(fill)) g.FillPath(b, p);
                if (border.A > 0)
                    using (Pen pen = new Pen(border)) g.DrawPath(pen, p);
            }
        }

        // Fills the control with whatever is behind it: the window gradient when the
        // nearest solid ancestor is a gradient panel, otherwise that ancestor's colour.
        public static void ClearBackdrop(Graphics g, Control c)
        {
            Control p = c.Parent;
            while (p != null && p.BackColor.A != 255) p = p.Parent;
            GradientPanel gp = p as GradientPanel;
            if (gp == null) { g.Clear(p != null ? p.BackColor : Theme.Bg); return; }
            PaintGradient(g, c, gp.IsSidebar ? Theme.SidebarRoot : Theme.ContentRoot, gp.IsSidebar);
        }

        // Paints the part of the window gradient that lies under target. The gradient spans
        // the root control, so every control samples the same picture.
        public static void PaintGradient(Graphics g, Control target, Control root, bool sidebar)
        {
            if (root == null || !root.IsHandleCreated || !target.IsHandleCreated ||
                root.ClientSize.Width < 2 || root.ClientSize.Height < 2)
            {
                g.Clear(sidebar ? Theme.Sidebar : Theme.Bg);
                return;
            }
            Point o = root.PointToClient(target.PointToScreen(Point.Empty));
            Rectangle full = new Rectangle(-o.X, -o.Y, root.ClientSize.Width, root.ClientSize.Height);
            using (LinearGradientBrush br = new LinearGradientBrush(full, Color.Black, Color.Black, sidebar ? 90f : 35f))
            {
                ColorBlend blend = new ColorBlend(3);
                blend.Positions = new float[] { 0f, 0.55f, 1f };
                blend.Colors = sidebar
                    ? new Color[] { Theme.Sidebar, Theme.Sidebar, Theme.SidebarGlow }
                    : new Color[] { Theme.BgGlow, Theme.Bg, Theme.BgDeep };
                br.InterpolationColors = blend;
                g.FillRectangle(br, new Rectangle(0, 0, target.ClientSize.Width, target.ClientSize.Height));
            }
        }

        // The first non-transparent background colour found above the control.
        public static Color Backdrop(Control c)
        {
            Control p = c.Parent;
            while (p != null)
            {
                if (p.BackColor.A == 255) return p.BackColor;
                p = p.Parent;
            }
            return Theme.Bg;
        }
    }

    // Dark, flat colours for the drop-down lists of Choice.
    class ThemeColorTable : ProfessionalColorTable
    {
        public override Color ToolStripDropDownBackground { get { return Theme.Field; } }
        public override Color ImageMarginGradientBegin { get { return Theme.Field; } }
        public override Color ImageMarginGradientMiddle { get { return Theme.Field; } }
        public override Color ImageMarginGradientEnd { get { return Theme.Field; } }
        public override Color MenuBorder { get { return Theme.CardBorder; } }
        public override Color MenuItemBorder { get { return Theme.AccentTint; } }
        public override Color MenuItemSelected { get { return Theme.AccentTint; } }
        public override Color MenuItemSelectedGradientBegin { get { return Theme.AccentTint; } }
        public override Color MenuItemSelectedGradientEnd { get { return Theme.AccentTint; } }
        public override Color MenuItemPressedGradientBegin { get { return Theme.AccentTint; } }
        public override Color MenuItemPressedGradientMiddle { get { return Theme.AccentTint; } }
        public override Color MenuItemPressedGradientEnd { get { return Theme.AccentTint; } }
        public override Color SeparatorDark { get { return Theme.CardBorder; } }
        public override Color SeparatorLight { get { return Theme.CardBorder; } }
    }

    // ====================================================================== logo
    // The DGI badge: a "D" with a small sparkle on an accent-coloured gradient tile.
    static class Logo
    {
        [DllImport("user32.dll")]
        static extern bool DestroyIcon(IntPtr handle);

        public static void Draw(Graphics g, Rectangle r)
        {
            g.SmoothingMode = SmoothingMode.AntiAlias;
            float s = Math.Min(r.Width, r.Height);
            float x0 = r.X, y0 = r.Y;
            Color light = Theme.Mix(Theme.Accent, Color.White, 0.72f);
            Color dark = Theme.Mix(Theme.Accent, Color.Black, 0.50f);

            RectangleF tile = new RectangleF(x0, y0, s - 1, s - 1);
            using (GraphicsPath tilePath = Gfx.Round(Rectangle.Round(tile), (int)Math.Round(s * 0.22f)))
            {
                using (LinearGradientBrush br = new LinearGradientBrush(tile, light, dark, 45f))
                    g.FillPath(br, tilePath);
                using (Pen edge = new Pen(Color.FromArgb(70, 255, 255, 255), Math.Max(1f, s * 0.012f)))
                    g.DrawPath(edge, tilePath);
            }

            // The D: a stem, a straight top and bottom, and a half circle.
            using (GraphicsPath d = new GraphicsPath())
            {
                d.StartFigure();
                d.AddLine(x0 + 0.30f * s, y0 + 0.27f * s, x0 + 0.47f * s, y0 + 0.27f * s);
                d.AddArc(x0 + 0.24f * s, y0 + 0.27f * s, 0.46f * s, 0.46f * s, -90f, 180f);
                d.AddLine(x0 + 0.47f * s, y0 + 0.73f * s, x0 + 0.30f * s, y0 + 0.73f * s);
                d.CloseFigure();
                using (Pen pen = new Pen(Color.White, 0.115f * s))
                {
                    pen.LineJoin = LineJoin.Round;
                    pen.StartCap = LineCap.Round;
                    pen.EndCap = LineCap.Round;
                    g.DrawPath(pen, d);
                }
            }

            // The sparkle: a four-point star.
            PointF[] star = new PointF[8];
            for (int i = 0; i < 8; i++)
            {
                double ang = -Math.PI / 2 + i * Math.PI / 4;
                float rad = (i % 2 == 0 ? 0.14f : 0.033f) * s;
                star[i] = new PointF(x0 + 0.755f * s + rad * (float)Math.Cos(ang), y0 + 0.245f * s + rad * (float)Math.Sin(ang));
            }
            using (SolidBrush white = new SolidBrush(Color.White))
                g.FillPolygon(white, star);
        }

        // The window and taskbar icon, in the current accent colour.
        public static Icon MakeIcon(int size)
        {
            using (Bitmap bmp = new Bitmap(size, size, System.Drawing.Imaging.PixelFormat.Format32bppArgb))
            {
                using (Graphics g = Graphics.FromImage(bmp))
                {
                    g.Clear(Color.Transparent);
                    Draw(g, new Rectangle(0, 0, size, size));
                }
                IntPtr handle = bmp.GetHicon();
                try
                {
                    return (Icon)Icon.FromHandle(handle).Clone();
                }
                finally
                {
                    DestroyIcon(handle);
                }
            }
        }
    }

    class LogoBox : Control
    {
        public LogoBox()
        {
            SetStyle(ControlStyles.UserPaint | ControlStyles.AllPaintingInWmPaint | ControlStyles.OptimizedDoubleBuffer | ControlStyles.ResizeRedraw, true);
            TabStop = false;
        }

        protected override void OnPaint(PaintEventArgs e)
        {
            Gfx.ClearBackdrop(e.Graphics, this);
            Logo.Draw(e.Graphics, new Rectangle(0, 0, Width, Height));
        }
    }

    // ====================================================================== containers
    // A rounded card. BackColor is the fill colour.
    class RoundPanel : Panel
    {
        public int RadiusPx = 10;
        public bool Bordered = true;

        public RoundPanel()
        {
            SetStyle(ControlStyles.OptimizedDoubleBuffer | ControlStyles.AllPaintingInWmPaint | ControlStyles.ResizeRedraw, true);
        }

        protected override void OnPaintBackground(PaintEventArgs e)
        {
            Gfx.ClearBackdrop(e.Graphics, this);
            Gfx.Fill(e.Graphics, new Rectangle(0, 0, Width - 1, Height - 1), Theme.Px(RadiusPx),
                BackColor, Bordered ? Theme.CardBorder : Color.Transparent);
        }
    }

    // A panel that paints the window gradient (content or sidebar variant).
    class GradientPanel : Panel
    {
        public bool IsSidebar;

        public GradientPanel()
        {
            SetStyle(ControlStyles.OptimizedDoubleBuffer | ControlStyles.AllPaintingInWmPaint | ControlStyles.ResizeRedraw, true);
        }

        protected override void OnPaintBackground(PaintEventArgs e)
        {
            Gfx.PaintGradient(e.Graphics, this, IsSidebar ? Theme.SidebarRoot : Theme.ContentRoot, IsSidebar);
        }
    }

    // A scrolling page. It can take the focus so the mouse wheel scrolls it.
    class ScrollPage : GradientPanel
    {
        public ScrollPage()
        {
            SetStyle(ControlStyles.Selectable, true);
            AutoScroll = true;
            TabStop = false;
        }

        // The gradient stays fixed while the cards scroll, so repaint everything.
        protected override void OnScroll(ScrollEventArgs se)
        {
            base.OnScroll(se);
            Invalidate(true);
        }

        protected override void OnMouseWheel(MouseEventArgs e)
        {
            base.OnMouseWheel(e);
            Invalidate(true);
        }

        protected override void OnMouseDown(MouseEventArgs e)
        {
            base.OnMouseDown(e);
            Focus();
        }
    }

    // The status line at the top: a tinted bar with a coloured stripe.
    class Banner : Control
    {
        public int Tone;   // 0 info (accent), 1 good, 2 warning, 3 problem

        public Banner()
        {
            SetStyle(ControlStyles.UserPaint | ControlStyles.AllPaintingInWmPaint | ControlStyles.OptimizedDoubleBuffer | ControlStyles.ResizeRedraw, true);
            TabStop = false;
        }

        protected override void OnTextChanged(EventArgs e)
        {
            base.OnTextChanged(e);
            Invalidate();
        }

        Color ToneColor()
        {
            switch (Tone)
            {
                case 1: return Theme.Good;
                case 2: return Theme.Warn;
                case 3: return Theme.Bad;
                default: return Theme.Accent;
            }
        }

        protected override void OnPaint(PaintEventArgs e)
        {
            Graphics g = e.Graphics;
            Gfx.ClearBackdrop(g, this);
            Color tone = ToneColor();
            Rectangle r = new Rectangle(0, 0, Width - 1, Height - 1);
            Gfx.Fill(g, r, Theme.Px(9), Theme.Mix(tone, Theme.Card, 0.20f), Theme.Mix(tone, Theme.Card, 0.55f));
            Gfx.Fill(g, new Rectangle(Theme.Px(9), Theme.Px(9), Theme.Px(4), Math.Max(4, Height - Theme.Px(18))),
                Theme.Px(2), tone, Color.Transparent);
            Rectangle tr = new Rectangle(Theme.Px(26), 0, Width - Theme.Px(40), Height);
            using (Font f = new Font(Font.FontFamily, Font.Size * 1.1f, FontStyle.Bold))
                TextRenderer.DrawText(g, Text, f, tr, Theme.Text,
                    TextFormatFlags.Left | TextFormatFlags.VerticalCenter | TextFormatFlags.WordBreak |
                    TextFormatFlags.EndEllipsis | TextFormatFlags.NoPrefix);
        }
    }

    // A small pill with a coloured dot: a status at a glance.
    class StatusChip : Control
    {
        public int Tone;   // 0 neutral, 1 good, 2 warning, 3 problem

        public StatusChip()
        {
            SetStyle(ControlStyles.UserPaint | ControlStyles.AllPaintingInWmPaint | ControlStyles.OptimizedDoubleBuffer | ControlStyles.ResizeRedraw, true);
            TabStop = false;
        }

        public void Set(string text, int tone)
        {
            Text = text;
            Tone = tone;
            Invalidate();
        }

        public int FitWidth()
        {
            Size t = TextRenderer.MeasureText(Text, Font, new Size(2000, 100), TextFormatFlags.NoPadding | TextFormatFlags.NoPrefix);
            return t.Width + Theme.Px(38);
        }

        Color ToneColor()
        {
            switch (Tone)
            {
                case 1: return Theme.Good;
                case 2: return Theme.Warn;
                case 3: return Theme.Bad;
                default: return Theme.Dim;
            }
        }

        protected override void OnTextChanged(EventArgs e) { base.OnTextChanged(e); Invalidate(); }

        protected override void OnPaint(PaintEventArgs e)
        {
            Graphics g = e.Graphics;
            Gfx.ClearBackdrop(g, this);
            Color tone = ToneColor();
            Rectangle r = new Rectangle(0, 0, Width - 1, Height - 1);
            Gfx.Fill(g, r, Height / 2, Theme.Mix(tone, Theme.Card, 0.16f), Theme.Mix(tone, Theme.Card, 0.45f));
            int dot = Theme.Px(8);
            g.SmoothingMode = SmoothingMode.AntiAlias;
            using (SolidBrush b = new SolidBrush(tone))
                g.FillEllipse(b, Theme.Px(12), (Height - dot) / 2, dot, dot);
            Rectangle tr = new Rectangle(Theme.Px(26), 0, Width - Theme.Px(30), Height);
            TextRenderer.DrawText(g, Text, Font, tr, Theme.Text,
                TextFormatFlags.Left | TextFormatFlags.VerticalCenter | TextFormatFlags.NoPrefix | TextFormatFlags.NoPadding);
        }
    }

    // An inline question with two buttons, shown at the bottom of the window instead of a dialog.
    class ConfirmBar : Control
    {
        public string Message = "";
        public string YesText = "Yes";
        public event EventHandler Yes;
        public event EventHandler No;
        Rectangle yesR, noR;
        int hoverBtn;

        public ConfirmBar()
        {
            SetStyle(ControlStyles.UserPaint | ControlStyles.AllPaintingInWmPaint | ControlStyles.OptimizedDoubleBuffer | ControlStyles.ResizeRedraw, true);
            TabStop = false;
        }

        public void Ask(string message, string yesText)
        {
            Message = message;
            YesText = yesText;
            Visible = true;
            Invalidate();
        }

        public void Cancel()
        {
            Visible = false;
            if (No != null) No(this, EventArgs.Empty);
        }

        void Layout2()
        {
            int bh = Theme.Px(34);
            int top = (Height - bh) / 2;
            int noW = Theme.Px(92);
            int yesW = Math.Max(Theme.Px(110), TextRenderer.MeasureText(YesText, Font).Width + Theme.Px(36));
            noR = new Rectangle(Width - Theme.Px(16) - noW, top, noW, bh);
            yesR = new Rectangle(noR.Left - Theme.Px(10) - yesW, top, yesW, bh);
        }

        protected override void OnMouseMove(MouseEventArgs e)
        {
            base.OnMouseMove(e);
            int h = yesR.Contains(e.Location) ? 1 : (noR.Contains(e.Location) ? 2 : 0);
            if (h != hoverBtn) { hoverBtn = h; Cursor = h > 0 ? Cursors.Hand : Cursors.Default; Invalidate(); }
        }

        protected override void OnMouseLeave(EventArgs e) { hoverBtn = 0; Invalidate(); base.OnMouseLeave(e); }

        protected override void OnMouseClick(MouseEventArgs e)
        {
            base.OnMouseClick(e);
            if (e.Button != MouseButtons.Left) return;
            if (yesR.Contains(e.Location))
            {
                Visible = false;
                if (Yes != null) Yes(this, EventArgs.Empty);
            }
            else if (noR.Contains(e.Location)) Cancel();
        }

        protected override void OnPaint(PaintEventArgs e)
        {
            Graphics g = e.Graphics;
            Gfx.ClearBackdrop(g, this);
            Layout2();
            Color tone = Theme.Warn;
            Rectangle r = new Rectangle(0, 0, Width - 1, Height - 1);
            Gfx.Fill(g, r, Theme.Px(9), Theme.Mix(tone, Theme.Card, 0.20f), Theme.Mix(tone, Theme.Card, 0.55f));
            Gfx.Fill(g, new Rectangle(Theme.Px(9), Theme.Px(9), Theme.Px(4), Math.Max(4, Height - Theme.Px(18))), Theme.Px(2), tone, Color.Transparent);
            Rectangle tr = new Rectangle(Theme.Px(26), 0, Math.Max(20, yesR.Left - Theme.Px(40)), Height);
            TextRenderer.DrawText(g, Message, Font, tr, Theme.Text,
                TextFormatFlags.Left | TextFormatFlags.VerticalCenter | TextFormatFlags.WordBreak | TextFormatFlags.EndEllipsis | TextFormatFlags.NoPrefix);
            Color none = Color.FromArgb(0, 0, 0, 0);
            Gfx.Fill(g, yesR, Theme.Px(7), hoverBtn == 1 ? Theme.AccentHover : Theme.Accent, none);
            TextRenderer.DrawText(g, YesText, Font, yesR, Theme.OnAccent, TextFormatFlags.HorizontalCenter | TextFormatFlags.VerticalCenter | TextFormatFlags.NoPrefix);
            Gfx.Fill(g, noR, Theme.Px(7), hoverBtn == 2 ? Theme.FieldHover : Theme.Field, Theme.CardBorder);
            TextRenderer.DrawText(g, "Cancel", Font, noR, Theme.Text, TextFormatFlags.HorizontalCenter | TextFormatFlags.VerticalCenter | TextFormatFlags.NoPrefix);
        }
    }

    class SearchItem
    {
        public string Page, Label, Tip;
        public object Target;   // the row or card this result leads to
    }

    // The list of search results: one clickable line per setting.
    class ResultList : Control
    {
        public List<SearchItem> Items = new List<SearchItem>();
        public event Action<SearchItem> Picked;
        int hover = -1;

        public ResultList()
        {
            SetStyle(ControlStyles.UserPaint | ControlStyles.AllPaintingInWmPaint | ControlStyles.OptimizedDoubleBuffer | ControlStyles.ResizeRedraw, true);
            Cursor = Cursors.Hand;
        }

        public int RowHeight { get { return Theme.Px(50); } }

        int HitIndex(Point p)
        {
            int i = p.Y / RowHeight;
            return (i >= 0 && i < Items.Count) ? i : -1;
        }

        protected override void OnMouseMove(MouseEventArgs e)
        {
            base.OnMouseMove(e);
            int i = HitIndex(e.Location);
            if (i != hover) { hover = i; Invalidate(); }
        }

        protected override void OnMouseLeave(EventArgs e) { hover = -1; Invalidate(); base.OnMouseLeave(e); }

        protected override void OnMouseClick(MouseEventArgs e)
        {
            base.OnMouseClick(e);
            int i = HitIndex(e.Location);
            if (i >= 0 && Picked != null) Picked(Items[i]);
        }

        protected override void OnPaint(PaintEventArgs e)
        {
            Graphics g = e.Graphics;
            Gfx.ClearBackdrop(g, this);
            int rh = RowHeight;
            using (Font bold = new Font(Font, FontStyle.Bold))
            using (Font small = new Font(Font.FontFamily, Font.Size * 0.92f))
            {
                for (int i = 0; i < Items.Count; i++)
                {
                    Rectangle r = new Rectangle(0, i * rh, Width - 1, rh - Theme.Px(6));
                    Gfx.Fill(g, r, Theme.Px(8), i == hover ? Theme.FieldHover : Theme.Field, Theme.CardBorder);
                    Rectangle l1 = new Rectangle(Theme.Px(14), r.Top + Theme.Px(4), r.Width - Theme.Px(28), Theme.Px(20));
                    Rectangle l2 = new Rectangle(Theme.Px(14), r.Top + Theme.Px(24), r.Width - Theme.Px(28), Theme.Px(18));
                    SearchItem it = Items[i];
                    string head = it.Page + "  \u203A  ";
                    Size hs = TextRenderer.MeasureText(head, Font, new Size(2000, 100), TextFormatFlags.NoPadding | TextFormatFlags.NoPrefix);
                    TextRenderer.DrawText(g, head, Font, l1, Theme.Dim, TextFormatFlags.Left | TextFormatFlags.VerticalCenter | TextFormatFlags.NoPadding | TextFormatFlags.NoPrefix);
                    Rectangle l1b = new Rectangle(l1.Left + hs.Width, l1.Top, Math.Max(10, l1.Width - hs.Width), l1.Height);
                    TextRenderer.DrawText(g, it.Label, bold, l1b, Theme.Text, TextFormatFlags.Left | TextFormatFlags.VerticalCenter | TextFormatFlags.NoPadding | TextFormatFlags.NoPrefix | TextFormatFlags.EndEllipsis);
                    TextRenderer.DrawText(g, it.Tip, small, l2, Theme.Dim, TextFormatFlags.Left | TextFormatFlags.VerticalCenter | TextFormatFlags.NoPadding | TextFormatFlags.NoPrefix | TextFormatFlags.EndEllipsis);
                }
            }
        }
    }

    // ====================================================================== buttons and switches
    enum BtnKind { Normal, Tint, Accent, Danger, Nav }

    class FlatButton : Button
    {
        public BtnKind Kind = BtnKind.Normal;
        public bool Dot;            // a small accent dot (the sidebar uses it for "this page has changes")
        bool selected;
        bool hover;
        bool down;
        float amt;                  // 0..1, the animated hover amount
        System.Windows.Forms.Timer anim;

        void StartAnim()
        {
            if (!IsHandleCreated || !Visible) { amt = hover ? 1f : 0f; Invalidate(); return; }
            if (anim == null)
            {
                anim = new System.Windows.Forms.Timer();
                anim.Interval = 15;
                anim.Tick += delegate
                {
                    float target = hover ? 1f : 0f;
                    amt += (target - amt) * 0.4f;
                    if (Math.Abs(target - amt) < 0.03f) { amt = target; anim.Stop(); }
                    Invalidate();
                };
            }
            anim.Start();
        }

        protected override void Dispose(bool disposing)
        {
            if (disposing && anim != null) anim.Dispose();
            base.Dispose(disposing);
        }

        static Color Blend(Color a, Color b, float t, Color back)
        {
            if (t <= 0.01f) return a;
            if (t >= 0.99f) return b;
            if (a.A == 0) a = back;
            if (b.A == 0) b = back;
            return Theme.Mix(b, a, t);
        }

        public FlatButton()
        {
            SetStyle(ControlStyles.UserPaint | ControlStyles.AllPaintingInWmPaint | ControlStyles.OptimizedDoubleBuffer | ControlStyles.ResizeRedraw, true);
            FlatStyle = FlatStyle.Flat;
            FlatAppearance.BorderSize = 0;
            Cursor = Cursors.Hand;
            TabStop = true;
        }

        public bool Selected
        {
            get { return selected; }
            set { selected = value; Invalidate(); }
        }

        protected override void OnMouseEnter(EventArgs e) { hover = true; StartAnim(); base.OnMouseEnter(e); }
        protected override void OnMouseLeave(EventArgs e) { hover = false; down = false; StartAnim(); base.OnMouseLeave(e); }
        protected override void OnMouseDown(MouseEventArgs e) { if (e.Button == MouseButtons.Left) down = true; Invalidate(); base.OnMouseDown(e); }
        protected override void OnMouseUp(MouseEventArgs e) { down = false; Invalidate(); base.OnMouseUp(e); }
        protected override void OnEnabledChanged(EventArgs e) { Invalidate(); base.OnEnabledChanged(e); }
        protected override void OnGotFocus(EventArgs e) { Invalidate(); base.OnGotFocus(e); }
        protected override void OnLostFocus(EventArgs e) { Invalidate(); base.OnLostFocus(e); }

        void Pick(bool h, out Color fill, out Color border, out Color text)
        {
            Color none = Color.FromArgb(0, 0, 0, 0);
            switch (Kind)
            {
                case BtnKind.Accent:
                    fill = h ? Theme.AccentHover : Theme.Accent; border = none; text = Theme.OnAccent;
                    break;
                case BtnKind.Tint:
                    fill = h ? Theme.Mix(Theme.Accent, Theme.Card, 0.32f) : Theme.AccentTint;
                    border = Theme.Mix(Theme.Accent, Theme.Card, 0.7f); text = Theme.AccentLight;
                    break;
                case BtnKind.Danger:
                    fill = Theme.Mix(Theme.Bad, Theme.Card, h ? 0.30f : 0.18f);
                    border = Theme.Mix(Theme.Bad, Theme.Card, 0.6f); text = Theme.Surface == 3 ? Theme.Bad : Theme.Mix(Theme.Bad, Color.White, 0.65f);
                    break;
                case BtnKind.Nav:
                    fill = selected ? Theme.Mix(Theme.Accent, Theme.Sidebar, 0.20f) : (h ? Theme.Field : none);
                    border = none; text = selected ? Theme.Text : (h ? Theme.Text : Theme.Dim);
                    break;
                default:
                    fill = h ? Theme.FieldHover : Theme.Field; border = Theme.CardBorder; text = Theme.Text;
                    break;
            }
        }

        protected override void OnPaint(PaintEventArgs e)
        {
            Graphics g = e.Graphics;
            Color back = Gfx.Backdrop(this);
            Gfx.ClearBackdrop(g, this);
            bool en = Enabled;
            Rectangle r = new Rectangle(0, 0, Width - 1, Height - 1);
            int rad = Theme.Px(7);
            Color none = Color.FromArgb(0, 0, 0, 0);
            Color f0, b0, t0, f1, b1, t1;
            Pick(false, out f0, out b0, out t0);
            Pick(true, out f1, out b1, out t1);
            Color fill = Blend(f0, f1, amt, back), border = Blend(b0, b1, amt, back), text = Blend(t0, t1, amt, back);
            if (down && en && fill.A > 0) fill = Theme.Mix(fill, Color.Black, 0.8f);
            if (!en)
            {
                if (fill.A > 0) fill = Theme.Mix(fill, back, 0.45f);
                if (border.A > 0) border = Theme.Mix(border, back, 0.45f);
                text = Theme.Mix(text, back, 0.5f);
            }
            Gfx.Fill(g, r, rad, fill, border);
            if (Kind == BtnKind.Nav && selected)
                Gfx.Fill(g, new Rectangle(0, Height / 4, Theme.Px(3), Height / 2), Theme.Px(1), Theme.Accent, none);
            if (Focused && ShowFocusCues && en)
                Gfx.Fill(g, new Rectangle(1, 1, Width - 3, Height - 3), rad, none, Theme.AccentLight);

            TextFormatFlags fl = TextFormatFlags.VerticalCenter | TextFormatFlags.NoPrefix | TextFormatFlags.EndEllipsis;
            Rectangle tr = new Rectangle(0, 0, Width, Height);
            if (Kind == BtnKind.Nav)
            {
                fl |= TextFormatFlags.Left;
                tr = new Rectangle(Theme.Px(18), 0, Width - Theme.Px(24), Height);
            }
            else
            {
                fl |= TextFormatFlags.HorizontalCenter;
                tr = new Rectangle(Theme.Px(6), 0, Width - Theme.Px(12), Height);
            }
            TextRenderer.DrawText(g, Text, Font, tr, text, fl);
            if (Kind == BtnKind.Nav && Dot)
            {
                int d = Theme.Px(7);
                g.SmoothingMode = SmoothingMode.AntiAlias;
                using (SolidBrush b = new SolidBrush(Theme.Accent))
                    g.FillEllipse(b, Width - Theme.Px(22), (Height - d) / 2, d, d);
            }
        }
    }

    // A switch. It is a CheckBox underneath, so Checked, CheckedChanged, the keyboard
    // and screen readers behave as before.
    class Toggle : CheckBox
    {
        bool hover;
        float pos;          // 0 = off, 1 = on; animated
        bool posInit;
        System.Windows.Forms.Timer anim;

        void StartSlide()
        {
            float t = Checked ? 1f : 0f;
            if (!IsHandleCreated || !Visible || !posInit) { pos = t; posInit = true; Invalidate(); return; }
            if (anim == null)
            {
                anim = new System.Windows.Forms.Timer();
                anim.Interval = 15;
                anim.Tick += delegate
                {
                    float target = Checked ? 1f : 0f;
                    pos += (target - pos) * 0.4f;
                    if (Math.Abs(target - pos) < 0.03f) { pos = target; anim.Stop(); }
                    Invalidate();
                };
            }
            anim.Start();
        }

        protected override void Dispose(bool disposing)
        {
            if (disposing && anim != null) anim.Dispose();
            base.Dispose(disposing);
        }

        public Toggle()
        {
            SetStyle(ControlStyles.UserPaint | ControlStyles.AllPaintingInWmPaint | ControlStyles.OptimizedDoubleBuffer | ControlStyles.ResizeRedraw, true);
            AutoSize = false;
            Cursor = Cursors.Hand;
        }

        protected override void OnMouseEnter(EventArgs e) { hover = true; Invalidate(); base.OnMouseEnter(e); }
        protected override void OnMouseLeave(EventArgs e) { hover = false; Invalidate(); base.OnMouseLeave(e); }
        protected override void OnCheckedChanged(EventArgs e) { StartSlide(); base.OnCheckedChanged(e); }
        protected override void OnEnabledChanged(EventArgs e) { Invalidate(); base.OnEnabledChanged(e); }
        protected override void OnGotFocus(EventArgs e) { Invalidate(); base.OnGotFocus(e); }
        protected override void OnLostFocus(EventArgs e) { Invalidate(); base.OnLostFocus(e); }

        protected override void OnPaint(PaintEventArgs e)
        {
            Graphics g = e.Graphics;
            Gfx.ClearBackdrop(g, this);
            if (!posInit) { pos = Checked ? 1f : 0f; posInit = true; }
            bool en = Enabled;
            int w = Theme.Px(38), h = Theme.Px(20);
            int top = (Height - h) / 2;
            Rectangle pill = new Rectangle(0, top, w - 1, h - 1);
            Color onFill = en ? (hover ? Theme.AccentHover : Theme.Accent) : Theme.Mix(Theme.Accent, Theme.Card, 0.4f);
            Color offFill = hover ? Theme.FieldHover : Theme.Field;
            Color fill = Theme.Mix(onFill, offFill, pos);
            Color border = pos > 0.5f ? Color.Transparent : (en ? Theme.Dim : Theme.CardBorder);
            Gfx.Fill(g, pill, h / 2, fill, border);
            int pad = Theme.Px(3);
            int d = h - 2 * pad - 1;
            int tx = pad + (int)Math.Round((w - 1 - pad - d - pad) * pos);
            g.SmoothingMode = SmoothingMode.AntiAlias;
            using (SolidBrush b = new SolidBrush(Theme.Mix(Color.White, Theme.Dim, pos)))
                g.FillEllipse(b, tx, top + pad, d, d);
            if (Focused && ShowFocusCues)
                Gfx.Fill(g, Rectangle.Inflate(pill, 2, 2), h / 2 + 2, Color.Transparent, Theme.AccentLight);
            if (Text.Length > 0)
            {
                Rectangle tr = new Rectangle(w + Theme.Px(10), 0, Math.Max(10, Width - w - Theme.Px(10)), Height);
                TextRenderer.DrawText(g, Text, Font, tr, en ? Theme.Text : Theme.Dim,
                    TextFormatFlags.Left | TextFormatFlags.VerticalCenter | TextFormatFlags.NoPrefix | TextFormatFlags.EndEllipsis);
            }
        }
    }

    // ====================================================================== choice (segmented or drop-down)
    // Replaces ComboBox. A few short options are shown as a segmented control,
    // longer lists as a drop-down. SelectedIndex and SelectedIndexChanged work like ComboBox's.
    class Choice : Control
    {
        string[] items = new string[0];
        int sel = -1;
        bool segmented;
        int segWidth;
        bool hover;
        int hoverSeg = -1;
        bool menuOpen;
        public event EventHandler SelectedIndexChanged;

        public Choice()
        {
            SetStyle(ControlStyles.UserPaint | ControlStyles.AllPaintingInWmPaint | ControlStyles.OptimizedDoubleBuffer |
                ControlStyles.ResizeRedraw | ControlStyles.Selectable, true);
            TabStop = true;
            Cursor = Cursors.Hand;
        }

        public static bool ShouldSegment(string[] list, Font font, int maxWidth, out int segmentWidth)
        {
            segmentWidth = 0;
            if (list.Length < 2 || list.Length > 4) return false;
            int widest = 0;
            foreach (string s in list)
            {
                if (s.Length > 12) return false;
                int w = TextRenderer.MeasureText(s, font, new Size(1000, 100), TextFormatFlags.NoPadding | TextFormatFlags.NoPrefix).Width;
                widest = Math.Max(widest, w);
            }
            segmentWidth = Math.Max(widest + Theme.Px(28), Theme.Px(54));
            return segmentWidth * list.Length <= maxWidth;
        }

        public void Setup(string[] list, bool segment, int segmentWidth)
        {
            items = list;
            segmented = segment;
            segWidth = segmentWidth;
            if (segmented) Width = segWidth * items.Length;
            Invalidate();
        }

        public int Count { get { return items.Length; } }

        public int SelectedIndex
        {
            get { return sel; }
            set
            {
                if (value == sel) return;
                sel = value;
                Invalidate();
                if (SelectedIndexChanged != null) SelectedIndexChanged(this, EventArgs.Empty);
            }
        }

        protected override void OnMouseEnter(EventArgs e) { hover = true; Invalidate(); base.OnMouseEnter(e); }
        protected override void OnMouseLeave(EventArgs e) { hover = false; hoverSeg = -1; Invalidate(); base.OnMouseLeave(e); }
        protected override void OnEnabledChanged(EventArgs e) { Invalidate(); base.OnEnabledChanged(e); }
        protected override void OnGotFocus(EventArgs e) { Invalidate(); base.OnGotFocus(e); }
        protected override void OnLostFocus(EventArgs e) { Invalidate(); base.OnLostFocus(e); }

        protected override void OnMouseMove(MouseEventArgs e)
        {
            base.OnMouseMove(e);
            if (!segmented || segWidth <= 0) return;
            int s = e.X / segWidth;
            if (s < 0 || s >= items.Length) s = -1;
            if (s != hoverSeg) { hoverSeg = s; Invalidate(); }
        }

        protected override void OnMouseDown(MouseEventArgs e)
        {
            base.OnMouseDown(e);
            if (e.Button != MouseButtons.Left) return;
            Focus();
            if (segmented)
            {
                int s = segWidth > 0 ? e.X / segWidth : -1;
                if (s >= 0 && s < items.Length) SelectedIndex = s;
            }
            else
            {
                ShowMenu();
            }
        }

        protected override bool IsInputKey(Keys keyData)
        {
            switch (keyData & Keys.KeyCode)
            {
                case Keys.Left:
                case Keys.Right:
                case Keys.Up:
                case Keys.Down:
                    return true;
            }
            return base.IsInputKey(keyData);
        }

        protected override void OnKeyDown(KeyEventArgs e)
        {
            base.OnKeyDown(e);
            if (!Enabled || items.Length == 0) return;
            int d = 0;
            if (e.KeyCode == Keys.Left || e.KeyCode == Keys.Up) d = -1;
            else if (e.KeyCode == Keys.Right || e.KeyCode == Keys.Down) d = 1;
            if (d != 0)
            {
                int n = Math.Max(0, Math.Min(items.Length - 1, sel + d));
                if (n != sel) SelectedIndex = n;
                e.Handled = true;
            }
            else if (!segmented && (e.KeyCode == Keys.Space || e.KeyCode == Keys.Enter || e.KeyCode == Keys.F4))
            {
                ShowMenu();
                e.Handled = true;
            }
        }

        void ShowMenu()
        {
            if (!Enabled || items.Length == 0) return;
            ContextMenuStrip menu = new ContextMenuStrip();
            ToolStripProfessionalRenderer renderer = new ToolStripProfessionalRenderer(new ThemeColorTable());
            renderer.RoundedEdges = false;
            menu.Renderer = renderer;
            menu.ShowImageMargin = false;
            menu.ShowCheckMargin = false;
            menu.BackColor = Theme.Field;
            menu.ForeColor = Theme.Text;
            menu.Font = Font;
            menu.MinimumSize = new Size(Width, 0);
            for (int i = 0; i < items.Length; i++)
            {
                ToolStripMenuItem item = new ToolStripMenuItem(items[i]);
                item.BackColor = Theme.Field;
                item.ForeColor = i == sel ? Theme.AccentLight : Theme.Text;
                item.Padding = new Padding(Theme.Px(6), Theme.Px(4), Theme.Px(6), Theme.Px(4));
                int index = i;
                item.Click += delegate { SelectedIndex = index; };
                menu.Items.Add(item);
            }
            menu.Closed += delegate
            {
                menuOpen = false;
                Invalidate();
                BeginInvoke(new MethodInvoker(delegate { menu.Dispose(); }));
            };
            menuOpen = true;
            Invalidate();
            menu.Show(this, new Point(0, Height + 2));
        }

        protected override void OnPaint(PaintEventArgs e)
        {
            Graphics g = e.Graphics;
            Gfx.ClearBackdrop(g, this);
            bool en = Enabled;
            bool focus = Focused && ShowFocusCues;
            Rectangle r = new Rectangle(0, 0, Width - 1, Height - 1);
            int rad = Theme.Px(7);
            TextFormatFlags fl = TextFormatFlags.NoPrefix | TextFormatFlags.NoPadding | TextFormatFlags.VerticalCenter | TextFormatFlags.EndEllipsis;
            if (segmented)
            {
                Gfx.Fill(g, r, rad, Theme.Field, focus ? Theme.Accent : Theme.CardBorder);
                for (int i = 0; i < items.Length; i++)
                {
                    Rectangle seg = new Rectangle(i * segWidth + 2, 2, segWidth - 3, Height - 5);
                    bool on = i == sel;
                    bool hot = en && i == hoverSeg;
                    if (on) Gfx.Fill(g, seg, Math.Max(2, rad - 2),
                        en ? Theme.Accent : Theme.Mix(Theme.Accent, Theme.Field, 0.4f), Color.Transparent);
                    else if (hot) Gfx.Fill(g, seg, Math.Max(2, rad - 2), Theme.FieldHover, Color.Transparent);
                    Color tc;
                    if (on) tc = en ? Theme.OnAccent : Theme.Mix(Theme.OnAccent, Theme.Field, 0.6f);
                    else tc = en ? (hot ? Theme.Text : Theme.Dim) : Theme.Mix(Theme.Dim, Theme.Field, 0.5f);
                    TextRenderer.DrawText(g, items[i], Font, seg, tc, fl | TextFormatFlags.HorizontalCenter);
                }
            }
            else
            {
                Gfx.Fill(g, r, rad, (hover || menuOpen) && en ? Theme.FieldHover : Theme.Field,
                    (focus || menuOpen) ? Theme.Accent : Theme.CardBorder);
                string text = (sel >= 0 && sel < items.Length) ? items[sel] : "";
                Rectangle tr = new Rectangle(Theme.Px(12), 0, Math.Max(10, Width - Theme.Px(40)), Height);
                TextRenderer.DrawText(g, text, Font, tr, en ? Theme.Text : Theme.Dim, fl | TextFormatFlags.Left);
                int cx = Width - Theme.Px(18);
                int cy = Height / 2;
                int a = Theme.Px(4);
                g.SmoothingMode = SmoothingMode.AntiAlias;
                using (Pen pen = new Pen(en ? Theme.Dim : Theme.Mix(Theme.Dim, Theme.Field, 0.5f), 1.6f * Theme.Scale))
                {
                    pen.StartCap = LineCap.Round; pen.EndCap = LineCap.Round; pen.LineJoin = LineJoin.Round;
                    g.DrawLines(pen, new Point[] { new Point(cx - a, cy - a / 2), new Point(cx, cy + a / 2), new Point(cx + a, cy - a / 2) });
                }
            }
        }
    }

    // ====================================================================== number (slider + typed value)
    // Replaces NumericUpDown: Minimum, Maximum, Value and ValueChanged work the same.
    class NumBox : Control
    {
        decimal min = 0m, max = 100m, step = 1m, val = 0m;
        int decimals = 0;
        readonly TextBox tb;
        bool dragging;
        bool hover;
        public event EventHandler ValueChanged;

        // Dec 10 2026 review: the settings are saved after a drag ends, not at every step. Any box being dragged
        // holds the save back; DragEnded fires once when the drag stops (mouse-up, or the mouse capture was lost,
        // for example to a message box).
        static int draggingCount;
        public static bool AnyDragging { get { return draggingCount > 0; } }
        public static event EventHandler DragEnded;

        public NumBox()
        {
            SetStyle(ControlStyles.UserPaint | ControlStyles.AllPaintingInWmPaint | ControlStyles.OptimizedDoubleBuffer | ControlStyles.ResizeRedraw, true);
            tb = new TextBox();
            tb.BorderStyle = BorderStyle.None;
            tb.TextAlign = HorizontalAlignment.Center;
            tb.MaxLength = 8;
            tb.BackColor = Theme.Field;
            tb.ForeColor = Theme.Text;
            tb.GotFocus += delegate { Invalidate(); tb.SelectAll(); };
            tb.Leave += delegate { Commit(); Invalidate(); };
            tb.KeyDown += OnEditKeyDown;
            Controls.Add(tb);
            UpdateText();
        }

        public TextBox Editor { get { return tb; } }
        public decimal Minimum { get { return min; } }
        public decimal Maximum { get { return max; } }

        public void Configure(decimal minimum, decimal maximum, decimal increment, int decimalPlaces)
        {
            min = minimum; max = maximum; step = increment <= 0m ? 1m : increment; decimals = decimalPlaces;
            val = Clamp(val);
            UpdateText();
            Invalidate();
        }

        public decimal Value
        {
            get { return val; }
            set { SetValue(value); }
        }

        decimal Clamp(decimal v)
        {
            return Math.Max(min, Math.Min(max, v));
        }

        void SetValue(decimal v)
        {
            v = Clamp(v);
            v = Math.Round(v, decimals);
            v = v / 1.0000000000000000000000000000m;   // drops trailing zeros: 1.50 -> 1.5
            if (v == val) { UpdateText(); return; }
            val = v;
            UpdateText();
            Invalidate();
            if (ValueChanged != null) ValueChanged(this, EventArgs.Empty);
        }

        void UpdateText()
        {
            tb.Text = val.ToString("F" + decimals, System.Globalization.CultureInfo.CurrentCulture);
        }

        void Commit()
        {
            decimal v;
            string t = tb.Text.Trim();
            // Dec 8 2026 (code skim L4): NumberStyles.Float, not Number: Number allows thousands separators, so on a
            // comma-decimal Windows "0.6" read as 6 before the invariant fallback was ever tried.
            if (decimal.TryParse(t, System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.CurrentCulture, out v) ||
                decimal.TryParse(t, System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out v))
                SetValue(v);
            else
                UpdateText();
        }

        void OnEditKeyDown(object sender, KeyEventArgs e)
        {
            if (e.KeyCode == Keys.Enter)
            {
                Commit(); tb.SelectAll();
                e.Handled = true; e.SuppressKeyPress = true;
            }
            else if (e.KeyCode == Keys.Up) { Commit(); SetValue(val + step); tb.SelectAll(); e.Handled = true; e.SuppressKeyPress = true; }
            else if (e.KeyCode == Keys.Down) { Commit(); SetValue(val - step); tb.SelectAll(); e.Handled = true; e.SuppressKeyPress = true; }
            else if (e.KeyCode == Keys.Escape) { UpdateText(); tb.SelectAll(); e.Handled = true; e.SuppressKeyPress = true; }
        }

        int ValueWidth { get { return Theme.Px(70); } }
        int TrackLeft { get { return Theme.Px(8); } }
        int TrackRight { get { return Width - ValueWidth - Theme.Px(18); } }

        void PositionEditor()
        {
            int w = ValueWidth;
            tb.Width = Math.Max(10, w - Theme.Px(14));
            tb.Left = Width - w + Theme.Px(6);
            tb.Top = Math.Max(0, (Height - tb.Height) / 2);
        }

        protected override void OnResize(EventArgs e) { base.OnResize(e); PositionEditor(); }
        protected override void OnFontChanged(EventArgs e) { base.OnFontChanged(e); PositionEditor(); }
        protected override void OnEnabledChanged(EventArgs e) { base.OnEnabledChanged(e); Invalidate(); }
        protected override void OnMouseEnter(EventArgs e) { hover = true; Invalidate(); base.OnMouseEnter(e); }
        protected override void OnMouseLeave(EventArgs e) { hover = false; Invalidate(); base.OnMouseLeave(e); }

        void SetFromX(int x)
        {
            int l = TrackLeft, r = TrackRight;
            if (r <= l) return;
            double t = (x - l) / (double)(r - l);
            t = Math.Max(0.0, Math.Min(1.0, t));
            decimal raw = min + (decimal)t * (max - min);
            decimal snapped = min + Math.Round((raw - min) / step) * step;
            SetValue(snapped);
        }

        protected override void OnMouseDown(MouseEventArgs e)
        {
            base.OnMouseDown(e);
            if (e.Button != MouseButtons.Left) return;
            if (e.X < Width - ValueWidth - Theme.Px(6))
            {
                StartDrag();
                tb.Focus();
                SetFromX(e.X);
            }
        }

        protected override void OnMouseMove(MouseEventArgs e)
        {
            base.OnMouseMove(e);
            // Dec 10 2026 review: the button was released where we did not see it (a message box took the mouse).
            if (dragging && (Control.MouseButtons & MouseButtons.Left) == 0) { EndDrag(); return; }
            if (dragging) SetFromX(e.X);
        }

        protected override void OnMouseUp(MouseEventArgs e)
        {
            base.OnMouseUp(e);
            EndDrag();
        }

        protected override void OnMouseCaptureChanged(EventArgs e)
        {
            base.OnMouseCaptureChanged(e);
            if (!Capture) EndDrag();
        }

        void StartDrag()
        {
            if (dragging) return;
            dragging = true;
            draggingCount++;
        }

        void EndDrag()
        {
            if (!dragging) return;
            dragging = false;
            if (draggingCount > 0) draggingCount--;
            if (DragEnded != null) DragEnded(this, EventArgs.Empty);
        }

        protected override void OnPaint(PaintEventArgs e)
        {
            Graphics g = e.Graphics;
            Gfx.ClearBackdrop(g, this);
            bool en = Enabled;
            int vw = ValueWidth;
            Rectangle vr = new Rectangle(Width - vw, 0, vw - 1, Height - 1);
            Gfx.Fill(g, vr, Theme.Px(7), Theme.Field, tb.Focused ? Theme.Accent : Theme.CardBorder);

            int l = TrackLeft, rgt = TrackRight;
            int cy = Height / 2;
            int th = Math.Max(3, Theme.Px(4));
            Rectangle track = new Rectangle(l, cy - th / 2, Math.Max(2, rgt - l), th);
            Gfx.Fill(g, track, th / 2, Theme.FieldHover, Color.Transparent);
            decimal range = max - min;
            double t = range > 0m ? (double)((val - min) / range) : 0.0;
            int tx = l + (int)Math.Round(t * (rgt - l));
            Color accent = en ? Theme.Accent : Theme.Mix(Theme.Accent, Theme.Field, 0.4f);
            Gfx.Fill(g, new Rectangle(l, cy - th / 2, Math.Max(th, tx - l), th), th / 2, accent, Color.Transparent);
            int d = Theme.Px(14);
            Rectangle thumb = new Rectangle(tx - d / 2, cy - d / 2, d, d);
            g.SmoothingMode = SmoothingMode.AntiAlias;
            using (SolidBrush b = new SolidBrush(en ? Color.White : Theme.Dim)) g.FillEllipse(b, thumb);
            if (en && (dragging || hover))
                using (Pen p = new Pen(Theme.AccentLight, 2f)) g.DrawEllipse(p, thumb);
        }
    }

    // A row of colour dots plus a "custom" dot.
    class AccentPicker : Control
    {
        public Color[] Colors = new Color[0];
        Color selected = Color.Empty;
        int hot = -1;
        public event EventHandler Picked;
        public event EventHandler CustomClicked;

        public AccentPicker()
        {
            SetStyle(ControlStyles.UserPaint | ControlStyles.AllPaintingInWmPaint | ControlStyles.OptimizedDoubleBuffer | ControlStyles.ResizeRedraw, true);
            Cursor = Cursors.Hand;
            TabStop = false;
        }

        public Color Selected
        {
            get { return selected; }
            set { selected = value; Invalidate(); }
        }

        int Dia { get { return Theme.Px(24); } }
        int Gap { get { return Theme.Px(10); } }

        int IndexAt(int x)
        {
            int i = x / (Dia + Gap);
            if (i < 0 || i > Colors.Length) return -1;
            return i;
        }

        protected override void OnMouseMove(MouseEventArgs e)
        {
            base.OnMouseMove(e);
            int i = IndexAt(e.X);
            if (i != hot) { hot = i; Invalidate(); }
        }

        protected override void OnMouseLeave(EventArgs e) { hot = -1; Invalidate(); base.OnMouseLeave(e); }

        protected override void OnMouseDown(MouseEventArgs e)
        {
            base.OnMouseDown(e);
            if (e.Button != MouseButtons.Left) return;
            int i = IndexAt(e.X);
            if (i < 0) return;
            if (i < Colors.Length)
            {
                selected = Colors[i];
                Invalidate();
                if (Picked != null) Picked(this, EventArgs.Empty);
            }
            else if (CustomClicked != null)
            {
                CustomClicked(this, EventArgs.Empty);
            }
        }

        protected override void OnPaint(PaintEventArgs e)
        {
            Graphics g = e.Graphics;
            Gfx.ClearBackdrop(g, this);
            g.SmoothingMode = SmoothingMode.AntiAlias;
            int d = Dia;
            int y = (Height - d) / 2;
            for (int i = 0; i <= Colors.Length; i++)
            {
                Rectangle c = new Rectangle(i * (d + Gap) + 2, y, d - 4, d - 4);
                c.Y = y + 2;
                bool custom = i == Colors.Length;
                if (!custom)
                {
                    using (SolidBrush b = new SolidBrush(Colors[i])) g.FillEllipse(b, c);
                    bool on = Colors[i].ToArgb() == selected.ToArgb();
                    if (on || i == hot)
                        using (Pen p = new Pen(on ? Color.White : Theme.Dim, on ? 2.2f : 1.5f))
                            g.DrawEllipse(p, Rectangle.Inflate(c, 3, 3));
                }
                else
                {
                    using (SolidBrush b = new SolidBrush(Theme.Field)) g.FillEllipse(b, c);
                    using (Pen p = new Pen(i == hot ? Theme.Text : Theme.Dim, 1.5f))
                    {
                        g.DrawEllipse(p, c);
                        int mx = c.X + c.Width / 2, my = c.Y + c.Height / 2, k = Math.Max(3, c.Width / 4);
                        g.DrawLine(p, mx - k, my, mx + k, my);
                        g.DrawLine(p, mx, my - k, mx, my + k);
                    }
                }
            }
        }
    }

    // ====================================================================== presets
    // Custom presets live in launcher.ini, one section per preset: [Preset <name>].
    static class NativeScreen
    {
        [DllImport("user32.dll")] static extern IntPtr GetDC(IntPtr hWnd);
        [DllImport("user32.dll")] static extern int ReleaseDC(IntPtr hWnd, IntPtr hDc);
        [DllImport("gdi32.dll")] static extern int GetDeviceCaps(IntPtr hDc, int index);

        // Physical pixels of the primary monitor, whatever the Windows scaling is.
        public static Size Primary()
        {
            Size fallback = Screen.PrimaryScreen.Bounds.Size;
            try
            {
                IntPtr dc = GetDC(IntPtr.Zero);
                if (dc == IntPtr.Zero) return fallback;
                int w = GetDeviceCaps(dc, 118);   // DESKTOPHORZRES
                int h = GetDeviceCaps(dc, 117);   // DESKTOPVERTRES
                ReleaseDC(IntPtr.Zero, dc);
                return (w > 0 && h > 0) ? new Size(w, h) : fallback;
            }
            catch (Exception) { return fallback; }
        }

        [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Unicode)]
        struct DevMode
        {
            [MarshalAs(UnmanagedType.ByValTStr, SizeConst = 32)] public string dmDeviceName;
            public short dmSpecVersion, dmDriverVersion, dmSize, dmDriverExtra;
            public int dmFields, dmPositionX, dmPositionY, dmDisplayOrientation, dmDisplayFixedOutput;
            public short dmColor, dmDuplex, dmYResolution, dmTTOption, dmCollate;
            [MarshalAs(UnmanagedType.ByValTStr, SizeConst = 32)] public string dmFormName;
            public short dmLogPixels;
            public int dmBitsPerPel, dmPelsWidth, dmPelsHeight, dmDisplayFlags, dmDisplayFrequency;
            public int dmICMMethod, dmICMIntent, dmMediaType, dmDitherType, dmReserved1, dmReserved2;
            public int dmPanningWidth, dmPanningHeight;
        }
        [DllImport("user32.dll", CharSet = CharSet.Unicode)]
        static extern bool EnumDisplaySettingsW(string deviceName, int modeNum, ref DevMode devMode);

        // The primary monitor's screen modes (width x height, largest first), for the game's
        // full screen resolution.
        public static List<Size> Modes()
        {
            List<Size> list = new List<Size>();
            try
            {
                DevMode mode = new DevMode();
                mode.dmSize = (short)Marshal.SizeOf(typeof(DevMode));
                for (int i = 0; EnumDisplaySettingsW(null, i, ref mode) && i < 2000; i++)
                {
                    Size s = new Size(mode.dmPelsWidth, mode.dmPelsHeight);
                    if (s.Width >= 1024 && s.Height >= 576 && !list.Contains(s)) list.Add(s);
                    mode.dmSize = (short)Marshal.SizeOf(typeof(DevMode));
                }
            }
            catch (Exception) { }
            list.Sort(delegate(Size a, Size b)
            {
                int c = (b.Width * b.Height).CompareTo(a.Width * a.Height);
                return c != 0 ? c : b.Width.CompareTo(a.Width);
            });
            return list;
        }
    }

    static class PresetStore
    {
        const string Prefix = "Preset ";

        // Built-in presets. They change only the quality-related settings (upscaling on and its
        // quality level, GI, reflections, AO); HDR, ultrawide, upscaler choice, sharpening, uncap,
        // and the fine-tuning values (intensity, radius, ...) stay as the user has them.
        public static readonly string[] BuiltInNames = { "Quality", "Balanced", "Performance", "Max" };

        public static bool IsBuiltIn(string name)
        {
            foreach (string n in BuiltInNames)
                if (string.Equals(n, name, StringComparison.OrdinalIgnoreCase)) return true;
            return false;
        }

        // scale: 1 Native AA, 2 Quality, 3 Balanced, 4 Performance.
        // gi: quality 0-3, res 0 Full / 1 Half, method 0 VB / 1 GT-VBGI.  sssr: rays (stored, 0 = 1 ray), steps.
        // ao: source 1 XeGTAO / 2 CORTAO / 3 GT-VBAO, quality 0-3.
        static List<string[]> Build(int scale, int giQ, int giRes, int giMethod, int sssrRays, int sssrSteps, int aoSource, int aoQ)
        {
            List<string[]> v = new List<string[]>();
            v.Add(new string[] { "DLSSMode", "1" });
            v.Add(new string[] { "ResolutionScalePreset", scale.ToString() });
            v.Add(new string[] { "SSGIEnabled", "1" });
            v.Add(new string[] { "SSGIQuality", giQ.ToString() });
            v.Add(new string[] { "SSGIResolution", giRes.ToString() });
            v.Add(new string[] { "SSGIMethod", giMethod.ToString() });
            v.Add(new string[] { "SSSREnabled", "1" });
            v.Add(new string[] { "SSSRRays", sssrRays.ToString() });
            v.Add(new string[] { "SSSRIterations", sssrSteps.ToString() });
            v.Add(new string[] { "SSSRCache", "0" });
            v.Add(new string[] { "AOSource", aoSource.ToString() });
            v.Add(new string[] { "AOQuality", aoQ.ToString() });
            return v;
        }

        public static List<string[]> BuiltInValues(string name)
        {
            if (string.Equals(name, "Quality", StringComparison.OrdinalIgnoreCase))
                return Build(2, 2, 0, 0, 1, 96, 1, 2);       // 67%, GI High Full, 2 rays, XeGTAO High
            if (string.Equals(name, "Balanced", StringComparison.OrdinalIgnoreCase))
                return Build(3, 1, 0, 0, 1, 80, 1, 1);       // 59%, GI Medium Full, 2 rays, XeGTAO Medium
            if (string.Equals(name, "Performance", StringComparison.OrdinalIgnoreCase))
                return Build(4, 0, 1, 0, 0, 64, 1, 0);       // 50%, GI Low Half, 1 ray, XeGTAO Low
            if (string.Equals(name, "Max", StringComparison.OrdinalIgnoreCase))
                return Build(1, 3, 0, 1, 3, 128, 3, 3);      // Native AA, GI Ultra Full GT-VBGI, 4 rays, GT-VBAO Ultra
            return new List<string[]>();
        }

        public static List<string> Names(string path)
        {
            List<string> list = new List<string>();
            // Dec 10 2026 review: through the ini cache (the preset match checked every preset by re-reading launcher.ini).
            Ini.CachedFile file = Ini.Load(path);
            if (file == null) return list;
            foreach (string raw in file.Lines)
            {
                string line = raw.Trim();
                if (!line.StartsWith("[" + Prefix) || !line.EndsWith("]")) continue;
                string name = line.Substring(1 + Prefix.Length, line.Length - 2 - Prefix.Length);
                if (name.Length > 0 && !list.Contains(name)) list.Add(name);
            }
            return list;
        }

        public static List<string[]> Load(string path, string name)
        {
            List<string[]> pairs = new List<string[]>();
            Ini.CachedFile file = Ini.Load(path);   // Dec 10 2026 review: through the ini cache
            if (file == null) return pairs;
            string header = "[" + Prefix + name + "]";
            bool inside = false;
            foreach (string raw in file.Lines)
            {
                string line = raw.Trim();
                if (line.StartsWith("["))
                {
                    inside = string.Equals(line, header, StringComparison.OrdinalIgnoreCase);
                    continue;
                }
                if (!inside) continue;
                int eq = line.IndexOf('=');
                if (eq <= 0) continue;
                pairs.Add(new string[] { line.Substring(0, eq).Trim(), line.Substring(eq + 1).Trim() });
            }
            return pairs;
        }

        // Creates the preset or overwrites its keys in place (so the list order stays).
        public static void Save(string path, string name, IList<string[]> pairs)
        {
            Ini.SetMany(path, Prefix + name, pairs);
        }

        public static void Remove(string path, string name)
        {
            if (!File.Exists(path)) return;
            string header = "[" + Prefix + name + "]";
            List<string> kept = new List<string>();
            bool skipping = false;
            bool removed = false;
            foreach (string raw in File.ReadAllLines(path))
            {
                string line = raw.Trim();
                if (line.StartsWith("["))
                {
                    skipping = string.Equals(line, header, StringComparison.OrdinalIgnoreCase);
                    if (skipping) removed = true;
                }
                if (!skipping) kept.Add(raw);
            }
            if (removed) Ini.SafeWriteAllLines(path, kept.ToArray());
        }

        // Null when the name is fine, otherwise what to tell the user.
        public static string Validate(string name)
        {
            if (name.Length == 0) return "Enter a name for the preset.";
            if (name.Length > 40) return "Use 40 characters or fewer.";
            if (name.IndexOfAny(new char[] { '[', ']', '=', ';', '\r', '\n' }) >= 0)
                return "The name cannot contain [ ] = or ; characters.";
            if (string.Equals(name, "Default", StringComparison.OrdinalIgnoreCase))
                return "\"Default\" is reserved for the default settings.";
            if (IsBuiltIn(name))
                return "\"" + name + "\" is a built-in preset. Choose another name.";
            return null;
        }
    }

    // A small dark dialog that asks for one line of text.
    class InputDialog : Form
    {
        [DllImport("dwmapi.dll")]
        static extern int DwmSetWindowAttribute(IntPtr hwnd, int attr, ref int value, int size);

        readonly TextBox tb;

        static int P(int value)
        {
            return Theme.Px(value);
        }

        public static string Ask(Form owner, string title, string prompt, string initial)
        {
            using (InputDialog d = new InputDialog(owner, title, prompt, initial))
                return d.ShowDialog(owner) == DialogResult.OK ? d.tb.Text : null;
        }

        InputDialog(Form owner, string title, string prompt, string initial)
        {
            Text = title;
            Font = owner.Font;
            AutoScaleMode = AutoScaleMode.None;
            FormBorderStyle = FormBorderStyle.FixedDialog;
            StartPosition = FormStartPosition.CenterParent;
            MaximizeBox = false;
            MinimizeBox = false;
            ShowInTaskbar = false;
            BackColor = Theme.Bg;
            ForeColor = Theme.Text;
            ClientSize = new Size(P(436), P(156));

            Label l = new Label();
            l.Text = prompt;
            l.AutoSize = false;
            l.BackColor = Color.Transparent;
            l.ForeColor = Theme.Text;
            l.SetBounds(P(18), P(16), P(400), P(22));
            Controls.Add(l);

            RoundPanel box = new RoundPanel();
            box.BackColor = Theme.Field;
            box.RadiusPx = 7;
            box.SetBounds(P(18), P(46), P(400), P(36));
            Controls.Add(box);
            tb = new TextBox();
            tb.BorderStyle = BorderStyle.None;
            tb.BackColor = Theme.Field;
            tb.ForeColor = Theme.Text;
            tb.MaxLength = 40;
            tb.Text = initial;
            tb.AccessibleName = prompt;
            box.Controls.Add(tb);
            tb.SetBounds(P(12), (P(36) - tb.Height) / 2, P(376), tb.Height);

            FlatButton ok = new FlatButton();
            ok.Kind = BtnKind.Accent;
            ok.Text = "Save";
            ok.DialogResult = DialogResult.OK;
            ok.SetBounds(P(222), P(104), P(92), P(36));
            Controls.Add(ok);
            FlatButton cancel = new FlatButton();
            cancel.Text = "Cancel";
            cancel.DialogResult = DialogResult.Cancel;
            cancel.SetBounds(P(326), P(104), P(92), P(36));
            Controls.Add(cancel);
            AcceptButton = ok;
            CancelButton = cancel;
            Shown += delegate { tb.Focus(); tb.SelectAll(); };
        }

        protected override void OnHandleCreated(EventArgs e)
        {
            base.OnHandleCreated(e);
            try
            {
                int on = Theme.Surface == 3 ? 0 : 1;
                if (DwmSetWindowAttribute(Handle, 20, ref on, 4) != 0) DwmSetWindowAttribute(Handle, 19, ref on, 4);
            }
            catch (Exception) { }
        }
    }

    class MainForm : Form
    {
        [DllImport("dwmapi.dll")]
        static extern int DwmSetWindowAttribute(IntPtr hwnd, int attr, ref int value, int size);

        // ---- The exe patch (the same 3-byte change as "Patch Detroit exe.cmd") ----
        // Steam Build 12158144 (SHA-256 ECF52321...C1CF; added Dec 7 2026, checked byte by byte on a copy, not
        // tried in game): the same function 0x6A0 bytes earlier, the same 0.7 and 0.1 constants. Its SteamStub
        // wrapper has module verification and code encryption off (flags 0x6), so changing these bytes is safe.
        static readonly byte[] Opcode = new byte[] { 0xF3, 0x0F, 0x10, 0x05 };
        static readonly ExeBuild[] ExeBuilds = new ExeBuild[] {
            new ExeBuild {
                Name = "Epic", Size = 57782272L, OpcodeOffset = 0x15C676L,
                OriginalDisplacement = new byte[] { 0xCE, 0x0D, 0xD4, 0x01 },  // 0.7
                LoweredDisplacement = new byte[] { 0x02, 0x7C, 0x77, 0x01 }    // 0.1
            },
            new ExeBuild {
                Name = "Steam", Size = 57986328L, OpcodeOffset = 0x15BFD6L,
                OriginalDisplacement = new byte[] { 0xD6, 0x05, 0xD4, 0x01 },  // 0.7
                LoweredDisplacement = new byte[] { 0x22, 0x72, 0x77, 0x01 }    // 0.1
            }
        };

        // The supported build with this exe's size, or null.
        static ExeBuild ExeBuildOf(string exe)
        {
            try
            {
                if (!File.Exists(exe)) return null;
                long size = new FileInfo(exe).Length;
                foreach (ExeBuild b in ExeBuilds)
                    if (b.Size == size) return b;
            }
            catch (Exception) { }
            return null;
        }

        static readonly string[] ModFiles = new string[] {
            "renodx-detroitbecomehuman.addon64",
            "renodx-detroitbecomehuman-effects.addon64",
            "amd_fidelityfx_loader_vk.dll",
            "amd_fidelityfx_upscaler_vk.dll",
            // AMD's signed frame generation DLL (shipped unmodified). Only loaded when frame
            // generation is set to AMD FSR (experimental, Off by default).
            "amd_fidelityfx_framegeneration_vk.dll"
        };
        const string FrameGenerationDll = "amd_fidelityfx_framegeneration_vk.dll";

        // ---- The two builds of the effects add-on (Dec 3 2026) ----
        // mod\<name> is the normal build; mod\rt\<name> is the ray-tracing build (the same source built with
        // ray tracing in). Both go into the game folder under the same name, so only one is ever loaded. The
        // Ray tracing switch decides which one is there: it is swapped while the game is closed.
        const string EffectsAddon = "renodx-detroitbecomehuman-effects.addon64";

        string ReleaseAddonSource() { return Path.Combine(Path.Combine(appDir, "mod"), EffectsAddon); }
        string RtAddonSource() { return Path.Combine(Path.Combine(Path.Combine(appDir, "mod"), "rt"), EffectsAddon); }
        bool RtWanted() { return chkRt != null && chkRt.Checked; }

        // Ray tracing will run at the next start, as far as the launcher can tell (switch on, mod on, an RT-capable
        // GPU and the ray-tracing add-on at hand). Only then are the cards it replaces greyed out.
        bool RtWillRun() { return RtWanted() && !modDisabled && RtGpuNotice().Length == 0 && File.Exists(RtAddonSource()); }

        // What ray tracing replaces while it runs (Dec 3 2026, the author: grey out what it overrides). From the add-on:
        // ray-traced reflections (Reflections shown = Ray traced) replace the SSR trace and use none of SSSR's
        // settings (Split keeps SSSR on the left half); RT GI takes SSGI's place in the GI composite whatever
        // Reflections shown says (Dec 4 2026: with Game's own the RT pass runs without the reflection trace); RTAO
        // takes the AO slot whatever the AO page says.
        // Contact shadows, cubemap reflections, Material colours and Coloured bounce keep working with it.
        const string RtKeepsSettings = " Your settings here are kept and come back when it is off.";
        string RtReplacesSssr()
        {
            return RtWillRun() && cmbRtView.SelectedIndex == 2
                ? "Ray tracing is on (Ray Tracing page) and its reflections replace these." + RtKeepsSettings : "";
        }
        string RtReplacesSsgi()
        {
            return RtWillRun() && chkRtGi.Checked && chkUpscale.Checked
                ? "Ray-traced global illumination is on (Ray Tracing page) and takes this card's place." + RtKeepsSettings : "";
        }
        string RtReplacesAo()
        {
            return RtWillRun() && chkRtAo.Checked
                ? "Ray-traced ambient occlusion is on (Ray Tracing page) and takes this card's place." + RtKeepsSettings : "";
        }

        // Where Install takes a mod file from: the effects add-on follows the Ray tracing switch.
        string ModSource(string name)
        {
            if (name == EffectsAddon && RtWanted()) return RtAddonSource();
            return Path.Combine(Path.Combine(appDir, "mod"), name);
        }

        // Content comparisons of large files are remembered by size and time, so the status checks that run
        // whenever the window is activated read each file only once.
        readonly Dictionary<string, bool> sameFileCache = new Dictionary<string, bool>();

        bool SameInstalledFile(string installed, string source)
        {
            try
            {
                if (!File.Exists(installed) || !File.Exists(source)) return false;
                FileInfo a = new FileInfo(installed), b = new FileInfo(source);
                if (a.Length != b.Length) return false;
                if (a.LastWriteTimeUtc == b.LastWriteTimeUtc) return true;
                string key = a.FullName + "|" + a.LastWriteTimeUtc.Ticks + "|" + b.FullName + "|" + b.LastWriteTimeUtc.Ticks;
                bool same;
                if (!sameFileCache.TryGetValue(key, out same))
                {
                    same = SameFiles(installed, source);
                    sameFileCache[key] = same;
                }
                return same;
            }
            catch (Exception)
            {
                return false;
            }
        }

        // Which effects add-on is in the game folder: 1 the normal build, 2 the ray-tracing build, 0 another
        // (older) one, -1 none (not installed, or turned off with "Mod enabled").
        // The test build (Dec 3 2026: the testing tools are only in it, never for players). Its install script
        // (wip\rt-poc\install-test.ps1) writes this file into the game folder; the launcher then leaves both
        // add-ons alone (no swap, no "update available") until "Install / update mod files" or the restore script.
        const string TestBuildMarker = "dgi-test-build.txt";
        static bool TestBuildInstalled(string folder)
        {
            try { return File.Exists(Path.Combine(folder, TestBuildMarker)); }
            catch (Exception) { return false; }
        }

        // 1 the normal build, 2 the ray-tracing build, 3 a test build, 0 another (older) one, -1 none.
        int InstalledEffectsBuild(string folder)
        {
            string dst = Path.Combine(folder, EffectsAddon);
            if (!File.Exists(dst)) return -1;
            if (TestBuildInstalled(folder)) return 3;
            if (SameInstalledFile(dst, ReleaseAddonSource())) return 1;
            if (SameInstalledFile(dst, RtAddonSource())) return 2;
            return 0;
        }

        // Puts the effects add-on that matches the Ray tracing switch into the game folder (the game must be
        // closed). It only swaps between the two builds this launcher carries: an older add-on is left for
        // "Install / update mod files". Returns an error text, or "" when nothing went wrong.
        string lastSyncError = "";   // a failed swap is reported once, not at every setting change

        string SyncEffectsAddon()
        {
            string folder = txtFolder.Text;
            if (!IsGameFolder(folder) || modDisabled || GameRunning()) return "";
            int have = InstalledEffectsBuild(folder);
            int want = RtWanted() ? 2 : 1;
            if (have == want || have <= 0 || have == 3) return "";   // 3: a test build is left alone
            string src = want == 2 ? RtAddonSource() : ReleaseAddonSource();
            if (!File.Exists(src)) return "Missing from the launcher's mod folder: " + src.Substring(appDir.Length).TrimStart('\\');
            string dest = Path.Combine(folder, EffectsAddon);
            string tmp = dest + ".new";
            try
            {
                File.Copy(src, tmp, true);
                if (new FileInfo(tmp).Length != new FileInfo(src).Length)
                    throw new IOException("Copying " + EffectsAddon + " into the game folder was incomplete.");
                // Replace swaps the file in one step: if it fails, the old file is still there.
                File.Replace(tmp, dest, null);
                return "";
            }
            catch (Exception ex)
            {
                try { if (File.Exists(tmp)) File.Delete(tmp); } catch (Exception) { }
                return ex.Message;
            }
        }

        // A GPU with ray tracing, judged by its name (NVIDIA RTX, AMD Radeon RX 6000 and newer and the
        // Radeon 600M / 700M / 800M graphics built into Ryzen chips, Intel Arc). Only used for a warning.
        static bool LooksRayTracingCapable(string name)
        {
            string n = name.ToUpperInvariant();
            if (n.Contains("RTX")) return true;
            if (n.Contains("INTEL") && n.Contains("ARC")) return true;
            if (n.Contains("RADEON"))
            {
                Match m = Regex.Match(n, @"RX\s*([6-9])\d{3}");
                if (m.Success) return true;
                if (Regex.IsMatch(n, @"\b[6-8][0-9]0M\b")) return true;
            }
            return false;
        }

        List<string> gpuNames;   // read once (the notice is asked for at every layout)

        string RtGpuNotice()
        {
            if (gpuNames == null) gpuNames = GetGpuNames();
            List<string> gpus = gpuNames;
            if (gpus.Count == 0) return "";
            foreach (string g in gpus) if (LooksRayTracingCapable(g)) return "";
            return "No GPU with ray tracing was found (" + string.Join(", ", gpus.ToArray()) +
                "). Ray tracing needs an NVIDIA RTX, AMD RX 6000 or newer, or Intel Arc card; without one the game starts without it.";
        }
        // Video memory of the graphics card in GB (read once; 0 = unknown).
        double gpuMemoryGb = -1;

        // Ray tracing together with frame generation on a card with less than 10 GB (Dec 7 2026). On the author's 8 GB
        // RTX 4060 at 3440x1440 DLSS frame generation ran out of video memory after ~30 min (Dec 5) and switched itself
        // off for the session. Only a note; nothing is changed. Shown on the Ray Tracing and Upscaling pages.
        string RtMemoryNotice()
        {
            if (!RtWanted() || FrameGenerationValue() == 0) return "";
            if (gpuMemoryGb < 0)
            {
                string unused;
                gpuMemoryGb = GetGpuMemory(out unused) / (1024.0 * 1024.0 * 1024.0);
            }
            if (gpuMemoryGb <= 0 || gpuMemoryGb >= 9.5) return "";
            return "Your graphics card has " + Math.Round(gpuMemoryGb) + " GB of video memory. Ray tracing together with frame generation " +
                "may run out of it after a long session; frame generation then pauses and comes back once memory is free again.";
        }

        // NVIDIA DLSS frame generation: NVIDIA's Streamline files. Never shipped with the mod;
        // the user copies them into the game folder from bin\x64 of NVIDIA's Streamline SDK.
        static readonly string[] NvidiaFrameGenerationDlls = new string[] {
            "sl.interposer.dll", "sl.common.dll", "sl.dlss_g.dll", "sl.reflex.dll", "sl.pcl.dll", "nvngx_dlssg.dll"
        };

        // [renodx-preset1] FrameGeneration: 0 Off, 1 AMD FSR, 2 NVIDIA DLSS.
        int FrameGenerationValue()
        {
            if (chkFg == null || !chkFg.Checked) return 0;
            return (cmbFgMethod != null && cmbFgMethod.SelectedIndex == 1) ? 2 : 1;
        }

        string MissingNvidiaFrameGenerationDlls(string folder)
        {
            List<string> missing = new List<string>();
            foreach (string name in NvidiaFrameGenerationDlls)
                if (!File.Exists(Path.Combine(folder, name))) missing.Add(name);
            return string.Join(", ", missing.ToArray());
        }

        const string Section = "renodx-preset1";

        // One line of a card. Rows belong to a block and can be hidden when they do not apply.
        class Row
        {
            public Panel Panel;
            public bool Advanced;
            public Func<bool> Applies;
            public Block Block;
            public Control Input;       // the value control (Choice, NumBox or Toggle) of a settings row
            public Label Caption;
            public string Tip = "";
            public object Default;      // the default value, captured once the page is built
            public Label ResetMark;     // the small reset arrow shown while the value differs from the default
            public bool KeepWhenGreyed; // stays usable while its card is greyed out (it still works then)
        }

        // One card on a page: an optional on/off switch, an optional "Advanced" link
        // that reveals the rows marked advanced, and the rows themselves.
        class Block
        {
            public RoundPanel Card;
            public Page Page;
            public CheckBox Switch;
            public Label AdvancedLink;
            public bool ShowAdvanced;
            public int HeaderHeight;
            public int FixedHeight;          // > 0: a card with hand-placed controls
            public FlowLayoutPanel Flow;     // a card that holds a wrapping button area
            public Action<int> OnResize;     // called with the card width
            public bool SwitchDefault, HasSwitchDefault;
            public Func<bool> Visible;       // null: always shown; else the whole card hides while it returns false
            // Greyed out (Dec 3 2026, the author): while this returns a reason, another feature (ray tracing) does this
            // card's job, so its controls are greyed and the reason is shown under the title. The values are kept.
            public Func<string> GreyedBy;
            public Label GreyNote;
        }

        class Page
        {
            public string Name;
            public ScrollPage Panel;
            public FlatButton Nav;
            public List<Block> Blocks = new List<Block>();
        }

        readonly string appDir;
        readonly string configPath;
        string epicAppName = "";
        bool loading = true;
        bool hasNvidia = true;
        Block currentBlock;
        Page currentPage;
        bool largeText = false;
        bool modDisabled = false;
        bool updatingMod = false;
        float uiScale = 1f;
        float textScale = 1f;
        string lastLogKey = "";
        int navY;
        readonly List<Row> rows = new List<Row>();
        readonly List<Page> pages = new List<Page>();
        Font fontBold;

        GradientPanel sidebar, contentHost, pageHost, bannerHost;
        Banner banner;
        AccentPicker accentPicker;
        Choice cmbSurface;
        TextBox txtFolder;
        Label lblExe, lblMod, lblReShade, lblDlss, lblSession, lblNote;
        CheckBox chkUpscale;
        Choice cmbUpscaler, cmbScale, cmbFsrVersion, cmbDlssPreset;
        Choice cmbFgMethod;  // under the frame generation card: 0 AMD FSR, 1 NVIDIA DLSS
        // Dec 13 2026 (the author: "add all the advanced options into the launcher"): NVIDIA DLSS only, display settings.
        Choice cmbFgMultiplier;  // FrameGenerationMultiplier: 0 = 2x ... 4 = 6x
        Choice cmbMfgUnlocker;   // MfgUnlocker: 0 Off, 1 On (read when the game starts)

        // Ray Tracing page (Dec 3 2026; the author: one launcher, ray tracing ships to everyone, experimental and
        // Off by default). [renodx-preset1] RayTracing and the RtPoc* keys: the same keys as the "DGI Ray
        // Tracing" window of the ray-tracing effects add-on. Saved with the display settings, never part of
        // a preset. The ray-tracing build of the effects add-on ships in mod\rt\ and is put into the game
        // folder while the switch is on (SyncEffectsAddon).
        CheckBox chkRt, chkRtShadows, chkRtAo, chkRtGi;
        Choice cmbRtView, cmbRtSpecOcc, cmbRtDenoise, cmbRtGhosts, cmbRtMemory, cmbRtUnflagged, cmbRtAim;
        // Dec 13 2026: the RT window's other reflection options (RtPocShadowMap, RtPocMaterialsLive, RtPocLampViews,
        // RtPocWiderCulling 0 Off / 1 15 m / 2 30 m, RtPocShine, RtPocSunSoft).
        Choice cmbRtOffscreen, cmbRtMaterials, cmbRtLampViews, cmbRtWiderCulling, cmbRtShine, cmbRtSunSoft;
        Choice cmbRtGlass;  // RtPocGlass (Dec 13 2026: shipped again, experimental, Off by default)
        Choice cmbRtShadowFilter, cmbRtAoHistory, cmbRtGiDenoise, cmbRtGiSvgf, cmbRtGameNormals, cmbRtAlbedoUse;
        Choice cmbRtKey;
        NumBox numRtRays, numRtIntensity, numRtSpecOccRadius, numRtShadowStrength, numRtAoStrength, numRtAoRadius;
        NumBox numRtGiIntensity, numRtGiRays, numRtGiFrames, numRtGiFade, numRtGiBounceLimit;

        // Settings that were only in the game's overlay until Dec 3 2026.
        Choice cmbJitter, cmbTexSharp, cmbWetMask;                     // Upscaling, Global Illumination
        NumBox numFsrBright, numFsrThin;                                              // Upscaling (FSR only)
        Choice cmbContactLength, cmbContactFilter, cmbContactLamps, cmbContactGlass;  // contact shadows
        Choice cmbSssrShortcuts;                                                      // Reflections
        Choice cmbSssrEarlyExit;                                                      // Reflections (Dec 13 2026)
        Choice cmbAoTemporal, cmbAoSkip, cmbAoBounce;                                 // Ambient Occlusion
        Choice cmbMbShutter, cmbMbQuality, cmbMbEven;                                 // motion blur (display settings)
        NumBox numLookFilm, numLookNatural, numLookNight, numLookHalation;            // HDR page, Looks (display settings)
        Choice cmbModKey;                                                             // Tools, Compare (display settings)
        Choice cmbGoMotionBlur;                                                       // the game's own Motion blur option

        // The game's own graphics options (Game graphics page), saved straight into the game's
        // GraphicOptions.JSON / WindowInfo.JSON. Choices and values as in the game's Options >
        // Video menu (read from the game on Nov 30, 2026).
        sealed class GameOption
        {
            public string File;      // GraphicOptionsFile or WindowInfoFile
            public string Key;       // the JSON key
            public string[] Values;  // the JSON value of each choice
            public Choice Box;
        }
        const string GraphicOptionsFile = "GraphicOptions.JSON";
        const string WindowInfoFile = "WindowInfo.JSON";
        readonly List<GameOption> gameOptions = new List<GameOption>();
        Choice cmbGoDisplay, cmbGoResolution;
        List<Size> goResolutions = new List<Size>();
        bool loadingGameOptions;
        NumBox numSharp;
        NumBox numFrameLimit;  // [renodx-preset1] FrameLimitFps (frames on screen), with chkFrameLimit
        NumBox numFrameLimitBackground;  // [renodx-preset1] FrameLimitBackground (fps when alt-tabbed, 0 = off)
        CheckBox chkGi;
        Choice cmbGiQuality, cmbGiRes, cmbGiMethod, cmbGiNormals;
        NumBox numGiIntensity, numGiBounce, numGiFade, numGiBounceLimit, numGiRadius, numGiThickness, numGiAo, numGiSmooth;
        CheckBox chkSssr;
        NumBox numSssrRays, numSssrIntensity, numSssrThickness, numSssrSteps, numSssrCacheStrength, numSssrCacheAge;
        Choice cmbSssrCache, cmbSssrCacheQuality, cmbSssrCacheLayers, cmbSssrCacheLifetime;
        Choice cmbSssrUnflagged, cmbSssrUnflaggedRays, cmbSssrCacheUnflagged, cmbSssrCacheSharp, cmbSssrCacheLookups;
        NumBox numSkinDetail, numSkinSoftness, numSkinShine, numSkinBleed;
        Choice cmbSkinQuality;
        // Beyond Ultra (Game graphics page; [renodx-preset1] Ultra*; never part of a preset) and the
        // game's own options each one needs on Ultra.
        Choice cmbUltraShadows, cmbUltraModel, cmbUltraTexture, cmbUltraVolumetric;
        Choice cmbGoShadow, cmbGoModel, cmbGoTexture, cmbGoVolumetric;
        Choice cmbGiDenoiser;
        Choice cmbCubeOcclusion, cmbCubeHardening;
        NumBox numCubeOccStrength, numCubeOccRadius, numCubeHardStrength;
        NumBox numCompareSplit;
        Choice cmbCompareKey;
        CheckBox chkAo;
        Choice cmbAoQuality, cmbAoMethod;
        NumBox numAoRadius, numAoStrength;
        CheckBox chkContact;
        NumBox numContactStrength;
        // Denoise Mode is one setting shown on two pages (GI and AO); the two boxes are kept in step.
        Choice cmbGiDenoise, cmbAoDenoise, cmbSssrDenoiser;
        NumBox numSssrDenoiseStability, numSssrDenoiseSharpness;
        NumBox numFilmGrain, numBloomStrength, numBloomThreshold, numBloomSize;
        const string DenoiseModeTip = "How much the mod's own filters clean up the noise of global illumination and improved ambient occlusion before DLSS / FSR sees it. Full is the normal, tuned look. Light uses smaller filters; Off skips them (GI keeps its temporal smoothing, AO is shown raw). DLSS / FSR also clean up noise, so Light or Off can look the same and cost less. Judge it in motion: noise shows up as boiling. The same setting is on the Global Illumination and Ambient Occlusion pages. Default Full.";
        Choice cmbDofMode, cmbDofQuality;
        NumBox numDofFocus, numDofBlur, numDofFar, numDofTransition;
        CheckBox chkUncap, chkFrameLimit, chkFg, chkModEnabled, chkEpic, chkAutoPatch, chkLarge;
        Button btnInstall, btnPatch, btnRestore, btnReset, btnClearSaved, btnUninstall, btnDiag;
        FlatButton btnLaunch;
        Choice cmbPreset;
        FlatButton btnPresetApply, btnPresetSave, btnPresetUpdate, btnPresetDelete;
        Label lblPresetInfo, lblPresetCurrent;
        // The built-in preset suggested for this PC (index into PresetStore.BuiltInNames, -1 = none) and why.
        int suggestedPreset = -1;
        string suggestedWhy = "";
        Label lblPresetSuggested;
        FlatButton btnPresetSuggested;
        Row lastRow;
        Button btnShortcut;
        bool defaultsReady;
        static readonly string[] TrackedPages = { "Upscaling", "Global Illumination", "Reflections", "Ambient Occlusion", "Ray Tracing", "Depth of Field & Blur", "HDR", "Ultrawide" };
        TextBox txtSearch;
        RoundPanel searchBox;
        ResultList resultList;
        Block secResults;
        Label lblNoResults, lblSummary;
        int searchIndex = -1, prevPage;
        bool searchNav;
        GradientPanel confirmHost;
        ConfirmBar confirmBar;
        Action confirmAction;
        System.Windows.Forms.Timer pulseTimer;
        Label pulseLabel;
        [DllImport("user32.dll", CharSet = CharSet.Unicode)]
        static extern IntPtr SendCue(IntPtr hWnd, int msg, IntPtr wParam, string lParam);
        FlatButton btnPresetExport, btnPresetImport;
        StatusChip chipExe, chipMod, chipReShade, chipGpu;
        Label lblHint, lblSaved;
        int gameCardWidth = 740;
        System.Windows.Forms.Timer saveTimer;
        // Dec 10 2026 review: slider changes are saved ~300 ms after the last step (or at once when the drag ends),
        // not at every step. pendingSave: a change is waiting for that save.
        System.Windows.Forms.Timer settingsSaveTimer;
        bool pendingSave;
        Button btnBugReport;   // Dec 10 2026 review: greyed out while the bug report zip is written in the background
        Choice cmbOutputMode, cmbToneMap, cmbPeakSource, cmbCas, cmbAspect;
        NumBox numPeakNits, numGameNits, numUiNits, numExposure, numHighlights, numShadows, numContrast, numSaturation,
            numHighSat, numBlowout, numFlare, numSceneGrade, numCone, numSlope, numCasStrength;
        CheckBox chkExpMatch;
        readonly List<string> presetNames = new List<string>();
        ToolTip tips = new ToolTip();

        public MainForm()
        {
            appDir = AppDomain.CurrentDomain.BaseDirectory;
            configPath = Path.Combine(appDir, "launcher.ini");
            largeText = Ini.Get(configPath, "Launcher", "LargeText", "0") == "1";
            float dpi = 96f;
            try
            {
                using (Graphics g = Graphics.FromHwnd(IntPtr.Zero)) dpi = g.DpiX;
            }
            catch (Exception) { }
            textScale = largeText ? 1.3f : 1f;
            uiScale = (dpi / 96f) * textScale;

            // Saved look (accent colour and surface style).
            int surface = ToInt(Ini.Get(configPath, "Launcher", "Surface", "0"), 0);
            Color accent;
            if (!Theme.TryParseHex(Ini.Get(configPath, "Launcher", "Accent", ""), out accent))
                accent = Theme.AccentChoices[0];
            Theme.Scale = uiScale;
            Theme.Set(surface, accent);

            Text = "Detroit DGI Launcher";
            FormBorderStyle = FormBorderStyle.Sizable;
            MaximizeBox = true;
            StartPosition = FormStartPosition.CenterScreen;
            AutoScaleMode = AutoScaleMode.None;
            Font = new Font("Segoe UI", 9f * textScale);
            hasNvidia = HasNvidiaGpu();
            BuildUi();
            // Dec 8 2026 (code skim L3): settings changed in the game's overlay since the last load or save are loaded
            // again, so the launcher's next change does not write its stale copy back over them.
            Activated += delegate { RefreshStatus(); LoadGameOptions(); ReloadIfIniChanged(); };
            Shown += delegate { Initialise(); };
        }

        int S(int value)
        {
            return (int)Math.Round(value * uiScale);
        }

        static int ColorRef(Color c)
        {
            return c.R | (c.G << 8) | (c.B << 16);
        }

        // Dark title bar (and, on Windows 11, a title bar in the window colour).
        // Older Windows versions ignore what they do not know.
        void ApplyTitleBar()
        {
            try
            {
                int on = Theme.Surface == 3 ? 0 : 1;
                if (DwmSetWindowAttribute(Handle, 20, ref on, 4) != 0) DwmSetWindowAttribute(Handle, 19, ref on, 4);
                int cap = ColorRef(Theme.Bg);
                DwmSetWindowAttribute(Handle, 35, ref cap, 4);
                int txt = ColorRef(Theme.Text);
                DwmSetWindowAttribute(Handle, 36, ref txt, 4);
                int bor = ColorRef(Theme.CardBorder);
                DwmSetWindowAttribute(Handle, 34, ref bor, 4);
            }
            catch (Exception) { }
        }

        protected override void OnHandleCreated(EventArgs e)
        {
            base.OnHandleCreated(e);
            ApplyTitleBar();
        }

        // Dark tooltips that stay up long enough to read the longer explanations.
        void ConfigureTooltips()
        {
            tips.OwnerDraw = true;
            tips.AutoPopDelay = 30000;
            tips.InitialDelay = 400;
            tips.ReshowDelay = 100;
            tips.Popup += delegate(object sender, PopupEventArgs e)
            {
                string t = tips.GetToolTip(e.AssociatedControl);
                Size sz = TextRenderer.MeasureText(t, Font, new Size(S(400), 0),
                    TextFormatFlags.WordBreak | TextFormatFlags.NoPadding | TextFormatFlags.NoPrefix);
                e.ToolTipSize = new Size(sz.Width + S(22), sz.Height + S(16));
            };
            tips.Draw += delegate(object sender, DrawToolTipEventArgs e)
            {
                e.Graphics.Clear(Theme.Card);
                using (Pen p = new Pen(Theme.Accent))
                    e.Graphics.DrawRectangle(p, 0, 0, e.Bounds.Width - 1, e.Bounds.Height - 1);
                Rectangle r = new Rectangle(S(11), S(8), e.Bounds.Width - S(22), e.Bounds.Height - S(16));
                TextRenderer.DrawText(e.Graphics, e.ToolTipText, Font, r, Theme.Text,
                    TextFormatFlags.WordBreak | TextFormatFlags.NoPadding | TextFormatFlags.NoPrefix);
            };
        }

        // ------------------------------------------------------------------ UI helpers
        Label AddLabelTo(Control parent, string text, string role, int x, int y, int w, int h)
        {
            Label l = new Label();
            l.Text = text; l.Tag = role;
            l.AutoSize = false;
            l.SetBounds(S(x), S(y), S(w), S(h));
            l.TextAlign = ContentAlignment.MiddleLeft;
            l.BackColor = Color.Transparent;
            l.ForeColor = Theme.RoleColor(role);
            parent.Controls.Add(l);
            return l;
        }

        // A page of the sidebar: its scrolling area and its navigation button.
        Page AddPage(string name)
        {
            Page p = new Page();
            p.Name = name;
            p.Panel = new ScrollPage();
            p.Panel.Dock = DockStyle.Fill;
            p.Panel.BackColor = Theme.Bg;
            p.Panel.Visible = false;
            pageHost.Controls.Add(p.Panel);

            FlatButton nav = new FlatButton();
            nav.Kind = BtnKind.Nav;
            nav.Text = name;
            nav.SetBounds(S(10), navY, S(204), S(36));
            navY += S(40);
            int index = pages.Count;
            nav.Click += delegate { ShowPage(index); };
            sidebar.Controls.Add(nav);
            p.Nav = nav;
            pages.Add(p);
            currentPage = p;
            currentBlock = null;
            return p;
        }

        // A card on the current page. Rows added next belong to it.
        Block AddBlock(string title, string tip, bool withSwitch)
        {
            Block b = new Block();
            b.Page = currentPage;
            b.HeaderHeight = S(48);
            RoundPanel card = new RoundPanel();
            card.BackColor = Theme.Card;
            card.Tag = "card";
            card.SetBounds(0, 0, S(700), S(60));
            currentPage.Panel.Controls.Add(card);
            b.Card = card;
            if (withSwitch)
            {
                Toggle box = new Toggle();
                box.Text = title;
                box.Font = fontBold;
                box.SetBounds(S(18), S(10), S(500), S(28));
                box.CheckedChanged += delegate { OnSettingChanged(); Relayout(); };
                card.Controls.Add(box);
                tips.SetToolTip(box, tip);
                b.Switch = box;
            }
            else
            {
                Label title2 = new Label();
                title2.Text = title;
                title2.Tag = "text";
                title2.Font = fontBold;
                title2.AutoSize = false;
                title2.TextAlign = ContentAlignment.MiddleLeft;
                title2.BackColor = Color.Transparent;
                title2.ForeColor = Theme.Text;
                title2.SetBounds(S(18), S(12), S(500), S(26));
                card.Controls.Add(title2);
            }
            // Every card gets an Advanced link; Relayout shows it only when the card has
            // advanced rows that apply (cards without a feature switch had none before, so
            // their advanced rows could never be opened).
            {
                Label link = new Label();
                link.Text = "Advanced ▸";
                link.Tag = "accent";
                link.AutoSize = false;
                link.TextAlign = ContentAlignment.MiddleRight;
                link.BackColor = Color.Transparent;
                link.ForeColor = Theme.AccentLight;
                link.Cursor = Cursors.Hand;
                link.SetBounds(S(560), S(13), S(122), S(22));
                link.Visible = false;
                link.Click += delegate { b.ShowAdvanced = !b.ShowAdvanced; Relayout(); };
                card.Controls.Add(link);
                b.AdvancedLink = link;
            }
            currentPage.Blocks.Add(b);
            currentBlock = b;
            return b;
        }

        // A card whose title is an on/off switch (the feature switch). Returns the switch.
        CheckBox AddFeature(string title, string tip)
        {
            return AddBlock(title, tip, true).Switch;
        }

        // Greys the current card out while reason() returns text (see Block.GreyedBy).
        void GreyWhen(Func<string> reason)
        {
            Block b = currentBlock;
            b.GreyedBy = reason;
            Label note = new Label();
            note.AutoSize = false;
            note.TextAlign = ContentAlignment.TopLeft;
            note.BackColor = Color.Transparent;
            note.Tag = "warn";
            note.ForeColor = Theme.Warn;
            note.Visible = false;
            b.Card.Controls.Add(note);
            b.GreyNote = note;
        }

        Panel AddRow(string label, bool advanced, Func<bool> applies)
        {
            Panel panel = new Panel();
            panel.BackColor = Color.Transparent;
            panel.SetBounds(0, 0, S(660), S(34));
            Label l = new Label();
            l.Text = label; l.AutoSize = false;
            l.SetBounds(0, 0, S(214), S(34));
            l.TextAlign = ContentAlignment.MiddleLeft;
            l.BackColor = Color.Transparent;
            l.Tag = advanced ? "dim" : "text";
            l.ForeColor = Theme.RoleColor((string)l.Tag);
            panel.Controls.Add(l);
            currentBlock.Card.Controls.Add(panel);
            Row row = new Row();
            row.Panel = panel; row.Advanced = advanced; row.Applies = applies; row.Block = currentBlock;
            rows.Add(row);
            row.Caption = l;
            lastRow = row;
            return panel;
        }

        Choice AddComboRow(string label, string[] items, string tip, bool advanced, Func<bool> applies)
        {
            Panel panel = AddRow(label, advanced, applies);
            Choice c = new Choice();
            int segW;
            bool seg = Choice.ShouldSegment(items, Font, S(340), out segW);
            c.Setup(items, seg, segW);
            c.Height = S(30); c.Left = S(222); c.Top = S(2);
            if (!seg) c.Width = S(340);
            c.AccessibleName = label;
            c.SelectedIndexChanged += delegate { OnSettingChanged(); };
            panel.Controls.Add(c);
            tips.SetToolTip(c, tip);
            lastRow.Input = c; lastRow.Tip = tip;
            return c;
        }

        NumBox AddNumRow(string label, decimal min, decimal max, decimal step, int decimals, string tip,
            bool advanced, Func<bool> applies)
        {
            Panel panel = AddRow(label, advanced, applies);
            NumBox n = new NumBox();
            n.Configure(min, max, step, decimals);
            n.SetBounds(S(222), S(2), S(340), S(30));
            n.AccessibleName = label;
            n.ValueChanged += delegate { QueueSettingSave(); };   // Dec 10 2026 review: saved a moment later
            panel.Controls.Add(n);
            tips.SetToolTip(n, tip);
            tips.SetToolTip(n.Editor, tip);
            lastRow.Input = n; lastRow.Tip = tip;
            return n;
        }

        Toggle AddToggleRow(string label, string tip)
        {
            Panel panel = AddRow(label, false, null);
            Toggle t = new Toggle();
            t.SetBounds(S(222), S(3), S(60), S(28));
            t.AccessibleName = label;
            panel.Controls.Add(t);
            if (tip.Length > 0) tips.SetToolTip(t, tip);
            lastRow.Input = t; lastRow.Tip = tip;
            return t;
        }

        FlatButton AddButtonRow(string label, string text, BtnKind kind)
        {
            Panel panel = AddRow(label, false, null);
            FlatButton b = new FlatButton();
            b.Kind = kind;
            b.Text = text;
            b.SetBounds(S(222), S(1), S(340), S(32));
            panel.Controls.Add(b);
            return b;
        }

        FlatButton MakeButton(Control parent, string text, BtnKind kind)
        {
            FlatButton b = new FlatButton();
            b.Kind = kind;
            b.Text = text;
            b.Size = new Size(S(212), S(36));
            b.Margin = new Padding(0, 0, S(8), S(8));
            parent.Controls.Add(b);
            return b;
        }

        bool EffectiveDlss()
        {
            if (!hasNvidia) return false;
            int choice = cmbUpscaler == null ? 0 : cmbUpscaler.SelectedIndex;
            if (choice == 2) return true;
            if (choice == 1) return false;
            return File.Exists(Path.Combine(txtFolder.Text, "nvngx_dlss.dll"));
        }

        void BuildUi()
        {
            BackColor = Theme.Bg;
            ForeColor = Theme.Text;
            DoubleBuffered = true;
            fontBold = new Font(Font, FontStyle.Bold);
            ConfigureTooltips();

            // The content area is added first and the sidebar after it, so docking gives
            // the sidebar its strip and the content the rest.
            contentHost = new GradientPanel();
            contentHost.Dock = DockStyle.Fill;
            contentHost.BackColor = Theme.Bg;
            Theme.ContentRoot = contentHost;
            Controls.Add(contentHost);
            pageHost = new GradientPanel();
            pageHost.Dock = DockStyle.Fill;
            pageHost.BackColor = Theme.Bg;
            contentHost.Controls.Add(pageHost);
            confirmHost = new GradientPanel();
            confirmHost.Dock = DockStyle.Bottom;
            confirmHost.Height = S(72);
            confirmHost.Padding = new Padding(S(24), S(6), S(24), S(16));
            confirmHost.BackColor = Theme.Bg;
            confirmHost.Visible = false;
            confirmBar = new ConfirmBar();
            confirmBar.Dock = DockStyle.Fill;
            confirmBar.Font = Font;
            confirmHost.Controls.Add(confirmBar);
            contentHost.Controls.Add(confirmHost);
            confirmBar.Yes += delegate
            {
                confirmHost.Visible = false;
                Action a = confirmAction;
                confirmAction = null;
                if (a != null) a();
            };
            confirmBar.No += delegate { confirmHost.Visible = false; confirmAction = null; };
            bannerHost = new GradientPanel();
            bannerHost.Dock = DockStyle.Top;
            bannerHost.Height = S(72);
            bannerHost.Padding = new Padding(S(24), S(18), S(24), S(6));
            bannerHost.BackColor = Theme.Bg;
            banner = new Banner();
            banner.Dock = DockStyle.Fill;
            bannerHost.Controls.Add(banner);
            contentHost.Controls.Add(bannerHost);

            sidebar = new GradientPanel();
            sidebar.IsSidebar = true;
            sidebar.Dock = DockStyle.Left;
            sidebar.Width = S(224);
            sidebar.BackColor = Theme.Sidebar;
            Theme.SidebarRoot = sidebar;
            Controls.Add(sidebar);
            LogoBox logo = new LogoBox();
            logo.SetBounds(S(18), S(16), S(44), S(44));
            logo.AccessibleName = "Detroit DGI logo";
            sidebar.Controls.Add(logo);
            Label brand = AddLabelTo(sidebar, "Detroit DGI", "text", 70, 14, 150, 28);
            brand.Font = new Font("Segoe UI Semibold", 13f * textScale);
            AddLabelTo(sidebar, "Graphical Improvements", "dim", 70, 40, 150, 20);
            navY = S(108);
            Icon = Logo.MakeIcon(32);

            searchBox = new RoundPanel();
            searchBox.Tag = "field";
            searchBox.BackColor = Theme.Field;
            searchBox.RadiusPx = 7;
            searchBox.SetBounds(S(12), S(68), S(200), S(30));
            sidebar.Controls.Add(searchBox);
            txtSearch = new TextBox();
            txtSearch.BorderStyle = BorderStyle.None;
            txtSearch.BackColor = Theme.Field;
            txtSearch.ForeColor = Theme.Text;
            txtSearch.AccessibleName = "Search settings";
            searchBox.Controls.Add(txtSearch);
            txtSearch.SetBounds(S(10), (S(30) - txtSearch.Height) / 2, S(180), txtSearch.Height);
            txtSearch.HandleCreated += delegate
            {
                try { SendCue(txtSearch.Handle, 0x1501, IntPtr.Zero, "Search settings (Ctrl+F)"); } catch (Exception) { }
            };
            txtSearch.TextChanged += delegate { SearchChanged(); };
            txtSearch.KeyDown += delegate(object sender, KeyEventArgs ke)
            {
                if (ke.KeyCode == Keys.Escape) { txtSearch.Text = ""; ke.SuppressKeyPress = true; }
                else if (ke.KeyCode == Keys.Enter && resultList != null && resultList.Items.Count > 0)
                {
                    GoToResult(resultList.Items[0]);
                    ke.SuppressKeyPress = true;
                }
            };

            GradientPanel sideBottom = new GradientPanel();
            sideBottom.IsSidebar = true;
            sideBottom.Dock = DockStyle.Bottom;
            sideBottom.Height = S(96);
            sideBottom.BackColor = Theme.Sidebar;
            sidebar.Controls.Add(sideBottom);
            btnLaunch = new FlatButton();
            btnLaunch.Kind = BtnKind.Accent;
            btnLaunch.Text = "Launch game";
            btnLaunch.Font = new Font("Segoe UI", 12f * textScale, FontStyle.Bold);
            btnLaunch.SetBounds(S(12), S(30), S(200), S(58));
            btnLaunch.Click += delegate { LaunchGame(); };
            sideBottom.Controls.Add(btnLaunch);
            lblSaved = AddLabelTo(sideBottom, "", "good", 12, 6, 200, 20);
            lblSaved.TextAlign = ContentAlignment.MiddleCenter;
            lblSaved.Visible = false;
            saveTimer = new System.Windows.Forms.Timer();
            saveTimer.Interval = 2500;
            saveTimer.Tick += delegate { saveTimer.Stop(); lblSaved.Visible = false; };
            settingsSaveTimer = new System.Windows.Forms.Timer();
            settingsSaveTimer.Interval = 300;
            settingsSaveTimer.Tick += delegate
            {
                settingsSaveTimer.Stop();
                if (!NumBox.AnyDragging) FlushPendingSave();   // while dragging, the mouse-up saves
            };
            NumBox.DragEnded += delegate { if (!NumBox.AnyDragging) FlushPendingSave(); };

            // ================================================================ Game page
            AddPage("Game");
            Block secGame = AddBlock("Game", "", false);
            secGame.FixedHeight = S(236);
            RoundPanel fieldBox = new RoundPanel();
            fieldBox.Tag = "field";
            fieldBox.BackColor = Theme.Field;
            fieldBox.RadiusPx = 7;
            fieldBox.SetBounds(S(18), S(50), S(560), S(34));
            secGame.Card.Controls.Add(fieldBox);
            txtFolder = new TextBox();
            txtFolder.BorderStyle = BorderStyle.None;
            txtFolder.ReadOnly = true;
            txtFolder.BackColor = Theme.Field;
            txtFolder.ForeColor = Theme.Text;
            txtFolder.AccessibleName = "Game folder";
            fieldBox.Controls.Add(txtFolder);
            txtFolder.SetBounds(S(12), (S(34) - txtFolder.Height) / 2, S(536), txtFolder.Height);
            FlatButton browse = new FlatButton();
            browse.Text = "Browse...";
            browse.SetBounds(S(590), S(50), S(92), S(34));
            browse.Click += delegate { BrowseForGame(); };
            secGame.Card.Controls.Add(browse);
            lblExe = AddLabelTo(secGame.Card, "", "text", 18, 96, 660, 22);
            lblMod = AddLabelTo(secGame.Card, "", "text", 18, 120, 660, 22);
            lblReShade = AddLabelTo(secGame.Card, "", "text", 18, 144, 660, 22);
            lblDlss = AddLabelTo(secGame.Card, "", "text", 18, 168, 660, 22);
            lblSession = AddLabelTo(secGame.Card, "", "dim", 18, 192, 660, 22);
            // The four detail lines are kept (the chips show them as tooltips and the first problem as a hint).
            lblExe.Visible = lblMod.Visible = lblReShade.Visible = lblDlss.Visible = false;
            chipExe = new StatusChip(); chipMod = new StatusChip(); chipReShade = new StatusChip(); chipGpu = new StatusChip();
            foreach (StatusChip c in new StatusChip[] { chipExe, chipMod, chipReShade, chipGpu })
            {
                c.Font = Font;
                c.Height = S(28);
                secGame.Card.Controls.Add(c);
            }
            lblHint = AddLabelTo(secGame.Card, "", "warn", 18, 164, 660, 22);
            lblHint.Visible = false;
            secGame.OnResize = delegate(int w)
            {
                fieldBox.Width = w - S(36) - S(104);
                txtFolder.Width = fieldBox.Width - S(24);
                browse.Left = w - S(18) - S(92);
                lblExe.Width = lblMod.Width = lblReShade.Width = lblDlss.Width = lblSession.Width = w - S(36);
                gameCardWidth = w;
                LayoutChips();
            };

            Block secSetup = AddBlock("Current setup", "", false);
            secSetup.FixedHeight = S(112);
            lblSummary = AddLabelTo(secSetup.Card, "", "text", 18, 48, 660, 54);
            lblSummary.TextAlign = ContentAlignment.TopLeft;
            secSetup.OnResize = delegate(int w) { lblSummary.Width = w - S(36); };

            Block secActions = AddBlock("Actions", "", false);
            FlowLayoutPanel flow = new FlowLayoutPanel();
            flow.BackColor = Color.Transparent;
            flow.WrapContents = true;
            flow.FlowDirection = FlowDirection.LeftToRight;
            flow.SetBounds(S(18), S(50), S(664), S(40));
            secActions.Card.Controls.Add(flow);
            secActions.Flow = flow;
            btnInstall = MakeButton(flow, "Install / update mod files", BtnKind.Tint);
            btnInstall.Click += delegate { InstallMod(); };
            btnPatch = MakeButton(flow, "Patch exe (allow <70%)", BtnKind.Normal);
            btnPatch.Click += delegate { PatchExe(); };
            btnRestore = MakeButton(flow, "Restore original exe", BtnKind.Normal);
            btnRestore.Click += delegate { RestoreExe(); };
            Button open = MakeButton(flow, "Open game folder", BtnKind.Normal);
            open.Click += delegate { OpenPath(txtFolder.Text); };
            Button log = MakeButton(flow, "Open ReShade.log", BtnKind.Normal);
            log.Click += delegate { OpenPath(Path.Combine(txtFolder.Text, "ReShade.log")); };
            btnDiag = MakeButton(flow, "Copy diagnostics", BtnKind.Normal);
            btnDiag.Click += delegate { CopyDiagnostics(); };
            tips.SetToolTip(btnDiag, "Copies the versions, your settings and the key lines of ReShade.log to the clipboard, ready to paste into a bug report.");
            Button bugReport = MakeButton(flow, "Make bug report", BtnKind.Normal);
            btnBugReport = bugReport;
            bugReport.Click += delegate { MakeBugReport(); };
            tips.SetToolTip(bugReport, "Saves one zip on your desktop with ReShade.log, your settings and recent crash files. Attach it to your bug report. Nothing is sent anywhere.");
            btnShortcut = MakeButton(flow, "Add desktop shortcut", BtnKind.Normal);
            btnShortcut.Click += delegate { AddDesktopShortcut(); };
            tips.SetToolTip(btnShortcut, "Puts a Detroit DGI Launcher shortcut on your desktop.");
            btnUninstall = MakeButton(flow, "Uninstall mod", BtnKind.Danger);
            btnUninstall.Click += delegate { UninstallMod(); };
            tips.SetToolTip(btnUninstall, "Removes the mod files from the game folder and restores the original exe. ReShade itself is not touched.");

            AddBlock("Launch options", "", false);
            chkModEnabled = AddToggleRow("Mod enabled",
                "Turn off to play the game without the mod (no upscaling, original look). The mod files are kept; turn it on again to use the mod.");
            chkModEnabled.Checked = true;
            chkModEnabled.CheckedChanged += delegate { OnModEnabledChanged(); };
            chkAutoPatch = AddToggleRow("Patch the exe automatically",
                "Patches the game exe when you install or launch, so resolution scales below 70% work.");
            chkAutoPatch.Checked = true;
            chkAutoPatch.CheckedChanged += delegate { SaveLauncherConfig(); RefreshStatus(); };
            chkEpic = AddToggleRow("Start through the Epic launcher", "");
            chkEpic.Checked = true;
            chkEpic.CheckedChanged += delegate { SaveLauncherConfig(); };
            chkLarge = AddToggleRow("Large text (for TVs)", "Makes the whole launcher larger. The launcher restarts when you change this.");
            chkLarge.Checked = largeText;
            chkLarge.CheckedChanged += delegate { OnLargeTextChanged(); };

            // ================================================================ Game graphics page
            // The game's own Options > Video settings, saved into its GraphicOptions.JSON and
            // WindowInfo.JSON (the game reads them when it starts). Not part of presets.
            AddPage("Game graphics");
            string[] offOn = { "Off", "On" };
            string[] lowToUltra = { "Low", "Medium", "High", "Ultra" };
            string[] offToUltra = { "Off", "Medium", "High", "Ultra" };
            string[] zeroToThree = { "0", "1", "2", "3" };
            string[] zeroOne = { "0", "1" };
            string[] falseTrue = { "false", "true" };
            AddBlock("Display", "", false);
            // DISPLAY_MODE as the game saves it: 0 full screen, 1 borderless windowed, 2 windowed
            // (checked in the game on Nov 30, 2026; its menu lists them in another order).
            cmbGoDisplay = AddGameOptionRow(WindowInfoFile, "DISPLAY_MODE", "Display mode",
                new string[] { "Full screen", "Windowed", "Borderless windowed" }, new string[] { "0", "2", "1" },
                "Full screen, a window, or a borderless window the size of the desktop. In Windowed mode the game shows an SDR picture, so HDR and frame generation need Full screen or Borderless windowed.", null);
            cmbGoResolution = AddGameOptionRow(null, null, "Resolution", new string[0], new string[0],
                "The screen resolution in full screen. Borderless windowed uses the desktop resolution; the window size for Windowed is set in the game's own menu.",
                delegate { return cmbGoDisplay.SelectedIndex == 0; });
            AddGameOptionRow(GraphicOptionsFile, "VSYNC", "VSync", offOn, falseTrue,
                "Syncs frames to the monitor's refresh so the picture doesn't tear. Can add a little input lag.", null);
            AddGameOptionRow(GraphicOptionsFile, "CASSHARPEN", "FidelityFX sharpening", offOn, falseTrue,
                "The game's own AMD FidelityFX sharpening. The mod has its own sharpening (Upscaling and HDR pages), so this is usually left Off.", null);
            AddBlock("Quality", "", false);
            cmbGoTexture = AddGameOptionRow(GraphicOptionsFile, "TEXTURE_QUALITY", "Texture quality", lowToUltra, zeroToThree,
                "Texture resolution. Higher needs more video memory.", null);
            AddGameOptionRow(GraphicOptionsFile, "TEXTURE_FILTERING", "Texture filtering", lowToUltra, zeroToThree,
                "Keeps textures sharp at a distance and at an angle.", null);
            cmbGoShadow = AddGameOptionRow(GraphicOptionsFile, "SHADOW_QUALITY", "Shadow quality", lowToUltra, zeroToThree,
                "Higher makes shadows sharper and more defined.", null);
            cmbGoModel = AddGameOptionRow(GraphicOptionsFile, "MODEL_QUALITY", "Model quality", lowToUltra, zeroToThree,
                "Higher shows detailed objects further away.", null);
            AddGameOptionRow(GraphicOptionsFile, "DEPTH_OF_FIELD", "Depth of field", new string[] { "Low", "High" }, zeroOne,
                "Quality of the game's depth of field blur. The mod's Depth of Field page changes how it looks.", null);
            cmbGoMotionBlur = AddGameOptionRow(GraphicOptionsFile, "MOTION_BLUR", "Motion blur", offToUltra, zeroToThree,
                "Blur on fast motion. Off turns it off. The mod's motion blur settings (Depth of Field & Blur page) need it above Off.", null);
            cmbGoVolumetric = AddGameOptionRow(GraphicOptionsFile, "VOLUMETRIC_LIGHTING", "Volumetric lighting", lowToUltra, zeroToThree,
                "Light shafts and fog. Higher is smoother and steadier.", null);
            AddGameOptionRow(GraphicOptionsFile, "SCREEN_SPACE_REFLECTION", "Screen space reflection", offToUltra, zeroToThree,
                "The game's reflections on floors, water and glass. The mod's improved reflections (Reflections page) replace them, so keep this above Off when you use those.", null);
            AddGameOptionRow(GraphicOptionsFile, "AMBIENT_OCCLUSION", "Ambient occlusion", offOn, zeroOne,
                "Soft shadows in corners and where objects touch. The mod's improved ambient occlusion (Ambient Occlusion page) replaces the game's, so keep this On when you use it.", null);
            AddGameOptionRow(GraphicOptionsFile, "BLOOM", "Bloom", offOn, zeroOne,
                "Makes bright areas of the screen glow.", null);

            // Beyond Ultra (effects add-on, quality_table.hpp): raises the game's own Ultra level.
            // Mod settings in ReShade.ini, saved with the display settings (never part of a preset).
            // All default Game. Unlike the rows above they can be changed while the game runs
            // (like every mod setting); the game picks them up the next time it loads.
            AddBlock("Beyond Ultra (experimental)", "", false);
            cmbUltraShadows = AddComboRow("Shadow resolution", new string[] { "Game", "1.5x", "2x" },
                "Experimental. Larger shadow maps than the game's Ultra, for sharper, steadier shadows, most of all outdoors and in sunlight. " +
                "Uses a lot of video memory: about +0.7 GB at 1.5x and +1.5 GB at 2x. Only with Shadow quality on Ultra. " +
                "Takes effect the next time the game loads (main menu, then Continue). Default Game.", false, null);
            cmbUltraModel = AddComboRow("Model detail distance", new string[] { "Game", "1.5x", "2x" },
                "Experimental. Keeps detailed models further away than the game's Ultra before it switches to simpler ones: less pop-in in streets and large rooms. " +
                "Costs some GPU time in big scenes. Only with Model quality on Ultra. " +
                "Takes effect the next time the game loads (main menu, then Continue). Default Game.", false, null);
            cmbUltraTexture = AddComboRow("Texture streaming memory", new string[] { "Game", "3 GB", "4 GB", "6 GB" },
                "Experimental. Video memory the game may fill with textures (its Ultra uses 2.5 GB). More keeps sharp textures loaded instead of blurry ones in big scenes. " +
                "Pick at most about half of your card's memory (4 GB on an 8 GB card). Only with Texture quality on Ultra. " +
                "Takes effect the next time the game loads (main menu, then Continue). Default Game.", false, null);
            cmbUltraVolumetric = AddComboRow("Volumetric lighting detail", new string[] { "Game", "Finer", "Finest" },
                "Experimental. A finer grid for light shafts and fog than the game's Ultra (cells of 6 or 4 pixels instead of 8): crisper light beams with less blockiness. " +
                "Costs some GPU time and about 0.1 GB at Finest. Only with Volumetric lighting on Ultra. " +
                "Takes effect the next time the game loads (main menu, then Continue). Default Game.", false, null);
            AddWarnRow(delegate { return BeyondUltraNotice(); });
            foreach (Choice c in new Choice[] { cmbUltraShadows, cmbUltraModel, cmbUltraTexture, cmbUltraVolumetric,
                                                cmbGoShadow, cmbGoModel, cmbGoTexture, cmbGoVolumetric })
                c.SelectedIndexChanged += delegate { Relayout(); };

            AddBlock("This page", "", false);
            AddWarnRow(delegate { return GameOptionsNotice(); });
            Block secGoNote = AddBlock("About these settings", "", false);
            secGoNote.FixedHeight = S(150);
            Label goNote = AddLabelTo(secGoNote.Card, "", "dim", 18, 48, 660, 94);
            goNote.TextAlign = ContentAlignment.TopLeft;
            goNote.Text = "These are the game's own settings from its Options > Video menu. Changes are saved straight into the game folder " +
                "and used the next time the game starts. The frame rate limit and resolution scale are set by the mod (Upscaling page); " +
                "brightness stays in the game's menu. Beyond Ultra is the mod's: it raises the game's Ultra level.";
            secGoNote.OnResize = delegate(int w) { goNote.Width = w - S(36); };

            // ================================================================ settings pages
            // ================================================================ Presets page
            AddPage("Presets");
            AddBlock("Presets", "", false);
            Panel presetRow = AddRow("Preset", false, null);
            cmbPreset = new Choice();
            cmbPreset.Setup(new string[] { "Default", "Quality", "Balanced", "Performance", "Max" }, false, 0);
            cmbPreset.SetBounds(S(222), S(2), S(340), S(30));
            cmbPreset.AccessibleName = "Preset";
            cmbPreset.SelectedIndexChanged += delegate { lblPresetInfo.Text = ""; UpdatePresetButtons(); };
            presetRow.Controls.Add(cmbPreset);
            tips.SetToolTip(cmbPreset, "Default is the launcher's default settings. Quality, Balanced, Performance and Max are built in. Your own presets appear below them.");
            btnPresetApply = AddButtonRow("", "Apply preset", BtnKind.Tint);
            btnPresetApply.Click += delegate { ApplyPreset(); };
            tips.SetToolTip(btnPresetApply, "Loads the selected preset into every setting on the Upscaling, Global Illumination, Reflections and Ambient Occlusion pages.");
            // Suggested preset (Dec 7 2026): from the graphics card's video memory, its name and the screen size.
            // Only a suggestion; nothing changes until the player applies it.
            suggestedPreset = SuggestPreset(out suggestedWhy);
            Panel sugRow = AddRow("Suggested for your PC", false, null);
            lblPresetSuggested = new Label();
            lblPresetSuggested.AutoSize = false;
            lblPresetSuggested.SetBounds(S(222), 0, S(480), S(34));
            lblPresetSuggested.Anchor = AnchorStyles.Left | AnchorStyles.Top | AnchorStyles.Right;
            lblPresetSuggested.TextAlign = ContentAlignment.MiddleLeft;
            lblPresetSuggested.BackColor = Color.Transparent;
            lblPresetSuggested.Tag = "text";
            lblPresetSuggested.ForeColor = Theme.Text;
            lblPresetSuggested.Text = suggestedPreset >= 0
                ? PresetStore.BuiltInNames[suggestedPreset] + " (" + suggestedWhy + ")"
                : "None (" + suggestedWhy + ")";
            sugRow.Controls.Add(lblPresetSuggested);
            string sugTip = "Picked from your graphics card's video memory: under 6 GB Performance, 6-8 GB Balanced, 10 GB or more Quality; " +
                "Max only for the strongest cards (RTX 4080 / 4090 / 5080 / 5090, RX 7900 XT / XTX, RX 9070 XT). " +
                "A 4K screen gets one step lower. Ray tracing and frame generation are not part of presets.";
            tips.SetToolTip(lblPresetSuggested, sugTip);
            btnPresetSuggested = AddButtonRow("", "Use suggested preset", BtnKind.Normal);
            btnPresetSuggested.Click += delegate
            {
                if (suggestedPreset < 0) return;
                cmbPreset.SelectedIndex = suggestedPreset + 1;
                ApplyPreset();
            };
            tips.SetToolTip(btnPresetSuggested, "Selects the suggested preset and applies it. " + sugTip);
            btnPresetSave = AddButtonRow("", "Save current settings as new preset...", BtnKind.Normal);
            btnPresetSave.Click += delegate { SavePresetNew(); };
            btnPresetUpdate = AddButtonRow("", "Update selected preset with current settings", BtnKind.Normal);
            btnPresetUpdate.Click += delegate { UpdatePreset(); };
            btnPresetDelete = AddButtonRow("", "Delete selected preset", BtnKind.Danger);
            btnPresetDelete.Click += delegate { DeletePreset(); };
            btnPresetExport = AddButtonRow("", "Export current settings to a file...", BtnKind.Normal);
            btnPresetExport.Click += delegate { ExportPreset(); };
            tips.SetToolTip(btnPresetExport, "Saves the settings on the Upscaling, Global Illumination, Reflections and Ambient Occlusion pages as a .dgipreset file you can share.");
            btnPresetImport = AddButtonRow("", "Import a preset from a file...", BtnKind.Normal);
            btnPresetImport.Click += delegate { ImportPreset(); };
            tips.SetToolTip(btnPresetImport, "Adds a .dgipreset file to your presets. It is not applied until you choose it and click Apply preset.");
            Panel curRow = AddRow("Current settings", false, null);
            lblPresetCurrent = new Label();
            lblPresetCurrent.AutoSize = false;
            lblPresetCurrent.SetBounds(S(222), 0, S(480), S(34));
            lblPresetCurrent.Anchor = AnchorStyles.Left | AnchorStyles.Top | AnchorStyles.Right;
            lblPresetCurrent.TextAlign = ContentAlignment.MiddleLeft;
            lblPresetCurrent.BackColor = Color.Transparent;
            lblPresetCurrent.Tag = "dim";
            lblPresetCurrent.ForeColor = Theme.Dim;
            curRow.Controls.Add(lblPresetCurrent);
            Panel infoRow = AddRow("", false, delegate { return lblPresetInfo != null && lblPresetInfo.Text.Length > 0; });
            lblPresetInfo = new Label();
            lblPresetInfo.AutoSize = false;
            lblPresetInfo.Dock = DockStyle.Fill;
            lblPresetInfo.TextAlign = ContentAlignment.MiddleLeft;
            lblPresetInfo.BackColor = Color.Transparent;
            lblPresetInfo.Tag = "good";
            lblPresetInfo.ForeColor = Theme.Good;
            infoRow.Controls.Clear();   // the empty caption label would cover the left part of the message
            infoRow.Controls.Add(lblPresetInfo);
            Block secBuilt = AddBlock("Built-in presets", "", false);
            secBuilt.FixedHeight = S(158);
            Label builtText = AddLabelTo(secBuilt.Card, "", "dim", 18, 48, 660, 100);
            builtText.TextAlign = ContentAlignment.TopLeft;
            // Keep in step with PresetStore.BuiltInValues.
            builtText.Text =
                "Quality: 67% render, GI High (full res), 2 reflection rays, XeGTAO High\r\n" +
                "Balanced: 59% render, GI Medium (full res), 2 reflection rays, XeGTAO Medium\r\n" +
                "Performance: 50% render, GI Low (half res), 1 reflection ray, XeGTAO Low\r\n" +
                "Max: native resolution, GI Ultra with GT-VBGI, 4 reflection rays, GT-VBAO Ultra";
            secBuilt.OnResize = delegate(int w) { builtText.Width = w - S(36); };
            Block secPresetNote = AddBlock("About presets", "", false);
            secPresetNote.FixedHeight = S(140);
            Label presetNote = AddLabelTo(secPresetNote.Card, "", "dim", 18, 48, 660, 84);
            presetNote.TextAlign = ContentAlignment.TopLeft;
            presetNote.Text = "Your own presets store every setting on the Upscaling, Global Illumination, Reflections and Ambient Occlusion pages, and the depth of field settings. " +
                "The built-in ones (Quality, Balanced, Performance, Max) only set the upscaling quality level and the quality of GI, reflections and AO, and leave your fine-tuning alone. " +
                "HDR, Ultrawide, ray tracing, motion blur, Mod enabled, frame generation, the frame limit, the launch options and the look are never part of a preset.";
            secPresetNote.OnResize = delegate(int w) { presetNote.Width = w - S(36); };

            AddPage("Upscaling");
            chkUpscale = AddFeature("DLSS / FSR upscaling",
                "Replaces the game's own TAA with DLSS (NVIDIA) or FSR. At Native AA it is anti-aliasing only; lower quality presets upscale. Needed for Screen-space GI.");
            cmbUpscaler = AddComboRow("Upscaler", new string[] { "Auto (DLSS on NVIDIA, otherwise FSR)", "FSR", "DLSS" },
                "Auto uses DLSS when an NVIDIA driver and nvngx_dlss.dll are present, otherwise FSR. nvngx_dlss.dll is not included: copy it into the game folder " +
                "from bin\\x64 of NVIDIA's Streamline SDK (streamline-sdk-v2.14.16.zip, github.com/NVIDIA-RTX/Streamline/releases). Needs a game restart.",
                false, null);
            if (!hasNvidia)
            {
                cmbUpscaler.Enabled = false;
                tips.SetToolTip(cmbUpscaler, "No NVIDIA GPU was found, so DLSS is not available and FSR is used.");
            }
            cmbScale = AddComboRow("Quality preset",
                new string[] { "Game setting", "Native AA (100%)", "Quality (67%)", "Balanced (59%)", "Performance (50%)", "Ultra Performance (33%)" },
                "The game's render scale: Quality, Balanced, Performance or Ultra Performance (1.5x, 1.7x, 2x, 3x upscaling), written into the game's GraphicOptions.JSON by the mod when the game starts. Everything below Native AA is under the game's own 70% minimum and needs the exe patch.",
                false, null);

            // Notice under the quality preset (game running, or presets below 70% needing the exe patch).
            Panel noteRow = AddRow("", false, delegate { return lblNote != null && lblNote.Text.Length > 0; });
            noteRow.Controls.Clear();
            lblNote = new Label();
            lblNote.AutoSize = false;
            lblNote.Dock = DockStyle.Fill;
            lblNote.TextAlign = ContentAlignment.MiddleLeft;
            lblNote.BackColor = Color.Transparent;
            lblNote.Tag = "warn";
            lblNote.ForeColor = Theme.Warn;
            noteRow.Controls.Add(lblNote);
            numSharp = AddNumRow("Sharpening (0-100)", 0, 100, 1, 0,
                "Sharpening applied to the DLSS/FSR output. 0 is off.", true, null);

            cmbFsrVersion = AddComboRow("FSR version", new string[] { "Auto (FSR 3.x)", "FSR 4 (AMD driver)" },
                "Auto uses the newest FSR 3.x. FSR 4 is only offered when the AMD graphics driver provides it (some Radeon cards); otherwise the newest 3.x is used. FSR 4 can be much slower on cards without dedicated hardware for it. Takes effect the next time FSR starts.",
                true, delegate { return !EffectiveDlss(); });
            cmbDlssPreset = AddComboRow("DLSS preset",
                new string[] { "Default", "A", "B", "C", "D", "E", "F", "J", "K", "L", "M" },
                "NVIDIA's DLSS render preset, applied to every quality level. Default lets the driver choose; an unsupported preset falls back to the default. Takes effect the next time DLSS starts.",
                true, delegate { return EffectiveDlss(); });
            // "Reset at camera cuts" (UpscalerCutReset) removed Dec 12 2026: the mod follows the game's own resets.
            cmbJitter = AddComboRow("Jitter pattern", new string[] { "Game (8 positions)", "AMD / NVIDIA (Halton)" },
                "DLSS and FSR rebuild fine detail from tiny camera shifts between frames. The game uses only 8 positions; AMD and NVIDIA ask for more at low render scales " +
                "(72 at Ultra Performance, 32 at Performance). AMD / NVIDIA uses their pattern, so edges and fine detail shimmer less below Native AA. " +
                "Needs a game restart. Default Game.", true, null);
            cmbTexSharp = AddComboRow("Texture sharpness", new string[] { "Off", "Recommended", "Half step" },
                "Sharper textures below Native AA. The game already sharpens its textures for the render scale; Recommended adds the extra step AMD and NVIDIA recommend " +
                "for upscaling, Half step half of it. Only the textures the game itself sharpens change. Can make fine metal and patterns sparkle; " +
                "Jitter pattern AMD / NVIDIA helps there. Needs a game restart. Default Off.", true, null);
            numFsrBright = AddNumRow("FSR bright pixel stability (%)", 0, 100, 5, 0,
                "FSR only. Steadier bright highlights: less sparkle on shiny edges and small lights. Too high can leave short trails behind bright moving things. " +
                "0 is AMD's own setting. Default 0.", true, delegate { return !EffectiveDlss(); });
            numFsrThin = AddNumRow("FSR thin object stability (%)", 0, 100, 5, 0,
                "FSR only. Less flicker on thin swaying things (leaves, hair, wires) where they cross each other. Too high can leave faint trails. " +
                "0 is AMD's own setting. Default 0.", true, delegate { return !EffectiveDlss(); });
            cmbWetMask = AddComboRow("Wet surface mask", new string[] { "Off", "On" },
                "Experimental. In rain, DLSS / FSR keep less of the previous frames on wet surfaces and puddles (the game's own anti-aliasing did the same), " +
                "so rain and wet reflections smear less while you move. Needs Screen-space GI on (Global Illumination page). Default On.",
                true, delegate { return chkGi != null && chkGi.Checked; });

            // ---- Frame rate ----
            chkUncap = AddFeature("Uncap FPS",
                "Sets the game's frame limit to Off each time the game starts. Off by default.");

            // ---- Frame limit (effects add-on, frame_limiter.hpp; saved with the display settings, never part of a preset)
            chkFrameLimit = AddFeature("Frame limit",
                "Caps how many frames per second reach the screen. " +
                "While frame generation runs, the game renders half of that and frame generation adds the rest; " +
                "in menus, pause and loading screens the whole limit applies. " +
                "To go above the game's own 30 or 60 fps limit, Uncap FPS must be on. " +
                "With G-Sync or FreeSync, set it a few fps under the refresh rate (about 189 at 200 Hz, 58 at 60 Hz). " +
                "Can also be changed in the game's ReShade overlay. Off by default.");
            numFrameLimit = AddNumRow("Frames per second", 30, 360, 1, 0,
                "Frames per second on screen. With frame generation running, the game itself renders half of this. " +
                "For G-Sync or FreeSync, a few fps under the refresh rate: about 189 at 200 Hz, 58 at 60 Hz. Default 60.",
                false, delegate { return chkFrameLimit != null && chkFrameLimit.Checked; });
            numFrameLimitBackground = AddNumRow("When alt-tabbed (fps)", 0, 120, 5, 0,
                "Caps the frame rate while the game window is not in front (alt-tabbed or behind another window), " +
                "to save power and heat. Works with or without the frame limit above. 0 = Off. Default Off.",
                false, null);
            chkFrameLimit.CheckedChanged += delegate { Relayout(); };

            // ---- Frame generation (experimental; saved with the display settings, never part of a preset)
            chkFg = AddFeature("Frame generation (experimental)",
                "Adds a generated frame after every rendered frame, so about twice as many frames are shown. " +
                "Needs DLSS / FSR upscaling on. " +
                "Works best from about 60 fps rendered; below that, fast motion can ghost. " +
                "Turn NVIDIA Smooth Motion off while using it. Takes effect the next time the game starts. Off by default.");
            cmbFgMethod = AddComboRow("Method", new string[] { "AMD FSR", "NVIDIA DLSS" },
                "AMD FSR works on any GPU. NVIDIA DLSS needs an RTX 40 or 50 series GPU and NVIDIA's Streamline files in the game folder " +
                "(sl.interposer, sl.common, sl.dlss_g, sl.reflex, sl.pcl and nvngx_dlssg .dll, from bin\\x64 of NVIDIA's Streamline SDK: " +
                "streamline-sdk-v2.14.16.zip at github.com/NVIDIA-RTX/Streamline/releases; not included with the mod). " +
                "NVIDIA DLSS also turns on NVIDIA Reflex. Both methods switch themselves off in menus, pause and loading screens.",
                false, null);
            Func<bool> fgDlss = delegate { return cmbFgMethod != null && cmbFgMethod.SelectedIndex == 1; };
            cmbFgMultiplier = AddComboRow("Frames per rendered frame", new string[] { "2x", "3x", "4x", "5x", "6x" },
                "NVIDIA DLSS only. How many frames are shown per rendered frame: 2x adds one generated frame (the default), 3x two, " +
                "4x three, and so on. More than 2x needs an RTX 50 series GPU, or MFG Unlocker on an RTX 40 / 30 / 20 (below). " +
                "If the GPU allows less, the highest allowed is used. Can also be changed while playing (ReShade overlay). Default 2x.",
                false, fgDlss);
            cmbMfgUnlocker = AddComboRow("MFG Unlocker", new string[] { "Off", "On" },
                "Experimental, NVIDIA DLSS only. Loads MFG Unlocker (github.com/dashdogy/MFG-Unlocker, not included with the mod) so an " +
                "RTX 40 / 30 / 20 can use more than 2x. Put MFGUnlocker.dll in the game folder (next to DetroitBecomeHuman.exe, " +
                "not renamed) and switch this on; in its own menu (Backspace) leave its MFG mode on \"Follow game\". Not needed on an " +
                "RTX 50. Takes effect the next time the game starts. Default Off.",
                false, fgDlss);

            FooterUpscaling();

            // ================================================================ Ray Tracing page
            // One switch for ray tracing; its effects each have their own card, shown while it is on. Every
            // value here is the ray-tracing add-on's own (memory: RT effects stand alone, own settings).
            AddPage("Ray Tracing");
            string[] rtOffOn = new string[] { "Off", "On" };
            string[] rtKeys = new string[] { "Off", "F9", "F11", "F12", "End", "Delete", "Insert" };
            Func<bool> rtOn = delegate { return chkRt != null && chkRt.Checked; };
            chkRt = AddFeature("Ray tracing (experimental)",
                "Experimental. Starts the game with ray tracing: real rays for reflections, so shiny floors, wet streets and glass can show what is beside, above or behind the camera, " +
                "not just what is on screen. Sun shadows, ambient occlusion and global illumination can then be ray traced too (their cards below). " +
                "Needs a GPU with ray tracing (NVIDIA RTX 20 series or newer, AMD RX 6000 or newer); tested on an RTX 4060 so far. " +
                "Costs a lot: roughly 5 to 15 ms of GPU time per frame, CPU time, and up to about 1 GB of video memory. " +
                "Puts the ray-tracing version of the mod into the game folder (switching it off puts the normal one back). Takes effect the next time the game starts. Off by default.");
            // The main switch has a card of its own (Dec 3 2026, the author: "there should be a main switch"); the
            // reflections are a card like the other ray-traced effects.
            {
                Block secRtMain = currentBlock;
                secRtMain.FixedHeight = S(118);
                Label rtMainText = AddLabelTo(secRtMain.Card, "", "dim", 18, 46, 660, 64);
                rtMainText.TextAlign = ContentAlignment.TopLeft;
                rtMainText.Text = "The main switch for every ray-traced effect. While it is on, the cards below choose what is ray traced, " +
                    "and the cards that ray tracing replaces on the Global Illumination, Reflections and Ambient Occlusion pages are greyed out " +
                    "(their settings are kept for when it is off). Takes effect the next time the game starts.";
                secRtMain.OnResize = delegate(int w) { rtMainText.Width = w - S(36); };
            }
            AddBlock("Ray-traced reflections", "", false);
            currentBlock.Visible = rtOn;
            cmbRtView = AddComboRow("Reflections shown", new string[] { "Game's own", "Split", "Ray traced" },
                "Ray traced is the normal choice. Game's own shows the screen-space reflections (the game's, or FidelityFX SSSR when that is on) instead of ray-traced ones; " +
                "ray-traced GI, AO and sun shadows keep working (only specular occlusion, part of the reflections, pauses). Split shows the game's on the left half and ray traced on the right. Default Ray traced.",
                false, null);
            numRtRays = AddNumRow("Rays per pixel", 2, 16, 1, 0,
                "How many reflection rays each shiny pixel gets. More gives cleaner, steadier reflections on rough surfaces and costs more GPU time, roughly in step with the number. Default 2.",
                false, null);
            numRtIntensity = AddNumRow("Reflection strength (%)", 0, 200, 5, 0,
                "Brightness of the ray-traced reflections. 100 is the game's own level. Default 100.",
                false, null);
            cmbRtSpecOcc = AddComboRow("Specular occlusion", rtOffOn,
                "Dims the game's baked reflection pictures (cubemaps) where a reflection ray finds something close by that should block them, such as under furniture or in corners. " +
                "Part of the ray-traced reflections: needs Reflections shown on Split or Ray traced. Default On.",
                false, null);
            numRtSpecOccRadius = AddNumRow("Specular occlusion range (m)", 0.2m, 5m, 0.1m, 1,
                "How far from a surface, in metres, something can be and still dim its baked reflection. Default 1.5.",
                true, delegate { return cmbRtSpecOcc != null && cmbRtSpecOcc.SelectedIndex == 1; });
            cmbRtDenoise = AddComboRow("Denoiser", rtOffOn,
                "Smooths the grain a few rays per pixel leave (AMD FidelityFX reflection denoiser). Off shows the raw result through the game's own filter: grainier, a little sharper. Default On.",
                true, null);
            cmbRtGhosts = AddComboRow("Remembered scenery", rtOffOn,
                "The game only draws what the camera sees. On keeps scenery in the ray-traced scene for about 10 minutes after it leaves the view, so a floor can still reflect " +
                "the ceiling while you look down. Off: only what is on screen right now can be reflected. Default On.",
                true, null);
            cmbRtMemory = AddComboRow("Colour memory", rtOffOn,
                "Remembers the colours surfaces had while they were on screen and uses them when a ray hits something hidden or off screen. Without it those spots show the game's own reflection. " +
                "The remembered colours are coarse (blocky up close) and fade after one to two minutes. Default On.",
                true, null);
            cmbRtUnflagged = AddComboRow("Reflect on all shiny surfaces", rtOffOn,
                "On also gives ray-traced reflections to smooth surfaces the game did not mark as reflective. Off keeps to the surfaces the game itself gives reflections. Default On.",
                true, null);
            cmbRtAim = AddComboRow("Baked reflection images", rtOffOn,
                "Where a ray hits scenery that has no remembered colour, On fills in the game's own baked reflection pictures, aimed at the hit. They are low detail and often " +
                "don't line up (dark blocks, stretched shapes), so this is Off by default. Needs a game restart.",
                true, null);
            cmbRtOffscreen = AddComboRow("Off-screen objects", rtOffOn,
                "The game draws the objects around you (behind and beside the camera too) into its sun shadow map. On adds those objects " +
                "to the ray-traced reflections, so they can be reflected even when they are off screen. Their shape is exact; their colour " +
                "comes from the colour memory, or the game's own reflection where none is known yet. Only reflections use them. Default On.",
                true, null);
            cmbRtMaterials = AddComboRow("Object materials", rtOffOn,
                "Reflected objects the screen does not show get their own texture colour, lit by the sun and the surroundings, instead of " +
                "a remembered colour. Default On.",
                true, null);
            cmbRtLampViews = AddComboRow("Lamp views", rtOffOn,
                "Experimental. The game also draws objects for its lamps' shadows, from each lamp's point of view. On adds those objects " +
                "to the ray-traced reflections too, so indoors and at night more off-screen things can be reflected live. Needs " +
                "Off-screen objects On. Default Off.",
                false, null);
            cmbRtWiderCulling = AddComboRow("Wider culling", new string[] { "Off", "15 m", "30 m" },
                "Experimental. The game normally skips everything the camera does not look at. This makes it also draw what is up to this " +
                "far beside the camera, so ray-traced reflections show more of the real, moving scene around you (mostly outdoors). Costs a " +
                "little speed (about 3% at 30 m). Turning it on from Off needs a game restart. Default Off.",
                false, null);
            cmbRtShine = AddComboRow("Material shine", rtOffOn,
                "Experimental. Objects seen in ray-traced reflections are shaded with the game's own roughness and metal values, and their " +
                "shine comes from the game's own reflection cubemaps instead of the plain ambient light. Needs Object materials; the " +
                "cubemap part also needs Baked reflection images. Default Off.",
                false, null);
            cmbRtSunSoft = AddComboRow("Soft sun shadows", rtOffOn,
                "Experimental. Sun shadows inside ray-traced reflections get the same soft edges as the game's own shadows. Needs Object " +
                "materials. Default Off.",
                false, null);
            cmbRtGlass = AddComboRow("Glass reflections (experimental)", rtOffOn,
                "Experimental. Windows and other glass get ray-traced reflections in place of the game's baked ones, so they can show " +
                "people and things behind the camera. Some angles can still lose the reflection. Needs DLSS or FSR upscaling. " +
                "Takes effect the next time the game starts. Default Off.",
                false, null);
            cmbRtSpecOcc.SelectedIndexChanged += delegate { Relayout(); };
            cmbRtView.SelectedIndexChanged += delegate { Relayout(); };

            chkRtShadows = AddFeature("Ray-traced sun shadows",
                "Traces a ray toward the sun from every pixel and darkens what the game's shadow maps miss: contact areas, small objects, thin things. " +
                "Works on its own: Contact shadows (Global Illumination page) can stay off. Switches while playing. Default Off.");
            currentBlock.Visible = rtOn;
            numRtShadowStrength = AddNumRow("Strength (%)", 0, 100, 5, 0,
                "How much of the sun's light the ray-traced shadows take away. 100 is all of it. Default 100.",
                false, null);
            cmbRtShadowFilter = AddComboRow("Flicker filter", rtOffOn,
                "Keeps each pixel's shadow over the last frames (following movement) so shadow edges don't flicker. Also smooths Contact shadows while on. " +
                "Off shows each frame's raw shadow. Default On.",
                false, null);

            chkRtAo = AddFeature("Ray-traced ambient occlusion",
                "Traces short rays to find what blocks ambient light (soft shadows in corners and where objects touch) and hands the result to the game's lighting " +
                "in place of its own AO. While on, it replaces whatever the Ambient Occlusion page chose. Switches while playing. Default Off.");
            currentBlock.Visible = rtOn;
            numRtAoStrength = AddNumRow("Strength (%)", 0, 200, 10, 0,
                "How dark occluded areas get. Default 100.",
                false, null);
            numRtAoRadius = AddNumRow("Radius (m)", 0.1m, 3m, 0.05m, 2,
                "How far, in metres, the rays look for something that blocks ambient light. Larger gives broader shading in corners. Default 0.6.",
                false, null);
            cmbRtAoHistory = AddComboRow("History", rtOffOn,
                "On: one ray per pixel, averaged over the last frames (cheaper and calm). Off: several rays every frame and no history (costs more). Default On.",
                true, null);

            chkRtGi = AddFeature("Ray-traced global illumination",
                "Bounce light from rays traced into the scene: light from lit walls, floors and objects spills onto what is around them, also from things off screen. " +
                "Works on its own: Screen-space GI (Global Illumination page) can stay off; if it is on, this takes its place. Works with any Reflections shown choice, " +
                "Game's own included. Needs DLSS / FSR upscaling on, like Screen-space GI. Switches while playing. Default Off.");
            currentBlock.Visible = rtOn;
            numRtGiIntensity = AddNumRow("Intensity (%)", 0, 300, 5, 0,
                "How strong the bounce light is. Default 100.",
                false, null);
            numRtGiRays = AddNumRow("Rays per sample", 1, 8, 1, 0,
                "Rays traced for each GI sample (one sample per 2x2 pixels). More is cleaner and costs more: one ray takes about 1-2 ms on an RTX 4060. Needs a game restart. Default 2.",
                false, null);
            // Material colours have no switch since the Dec 5 2026 menu cleanup: the mod turns them on when RT GI is on
            // at start (RtPocAlbedo is no longer read).
            cmbRtAlbedoUse = AddComboRow("Use material colours", rtOffOn,
                "On: the GI uses the game's own material colours (captured automatically while RT GI is on; the first start after turning RT GI on is slower). Off: the older estimate from the lit picture, to compare. Default On.",
                true, null);
            numRtGiFade = AddNumRow("Fade distance (m)", 0, 200, 10, 0,
                "Bounce light fades out from half this distance to this distance, in metres. 0 = no fade. Default 80.",
                true, null);
            numRtGiBounceLimit = AddNumRow("Bounce limit (%)", 0, 1000, 25, 0,
                "Caps the added bounce light at this share of the pixel's own brightness, so dark corners don't glow. 0 = no limit. Default 200.",
                true, null);
            cmbRtGiDenoise = AddComboRow("Noise filter", new string[] { "Old", "New" },
                "Old: the default; with the smoothing gather it gives the cleanest result. New: each pixel's history over up to the History frames below, with evenly spread rays. Default Old.",
                true, null);
            numRtGiFrames = AddNumRow("History frames", 4, 64, 1, 0,
                "How many frames the noise filter averages at most. More is calmer; fewer reacts faster to moving lights. Default 64.",
                true, delegate { return cmbRtGiDenoise != null && cmbRtGiDenoise.SelectedIndex == 1; });
            cmbRtGiSvgf = AddComboRow("SVGF smoothing", rtOffOn,
                "A last filter that removes the remaining specks along surfaces, never across edges (about 0.6 ms). Default On.",
                true, delegate { return cmbRtGiDenoise != null && cmbRtGiDenoise.SelectedIndex == 1; });
            cmbRtGameNormals = AddComboRow("Use game normals", rtOffOn,
                "Aims the GI rays and the sun-shadow rays with the game's own surface directions (normal maps included); directions rebuilt from depth are used only where the game has none. Default On.",
                true, null);
            cmbRtGiDenoise.SelectedIndexChanged += delegate { Relayout(); };

            AddBlock("Keys", "", false);
            currentBlock.Visible = rtOn;
            cmbRtKey = AddComboRow("Ray tracing on / off key", rtKeys,
                "Press while playing to pause every ray-traced effect and press again to bring them back, to compare. Your settings stay as they are. " +
                "Ignored if it is the same key as the Mod / Vanilla key or the comparison screenshot key (Tools page). Default F12.",
                false, null);

            Block secRtNote = AddBlock("About ray tracing", "", false);
            secRtNote.FixedHeight = S(152);
            Label rtNote = AddLabelTo(secRtNote.Card, "", "dim", 18, 48, 660, 96);
            rtNote.TextAlign = ContentAlignment.TopLeft;
            rtNote.Text = "Ray tracing is experimental. It is set when the game starts, so changes to the switch above take effect at the next Launch. " +
                "The ray-traced effects work on their own: the Global Illumination, Reflections and Ambient Occlusion pages can stay off, " +
                "and what ray tracing replaces there is greyed out while it is on. " +
                "In the game, the \"DGI Ray Tracing\" window of the ReShade overlay has the same settings. None of them are part of a preset.";
            secRtNote.OnResize = delegate(int w) { rtNote.Width = w - S(36); };
            chkRt.CheckedChanged += delegate { Relayout(); };
            AddPageFooter("Ray Tracing", ResetRtControls,
                delegate { return (RtWanted() && !File.Exists(RtAddonSource())) ? "The ray-tracing version of the mod is missing from the launcher's mod\\rt folder, so ray tracing can't start. Unzip the whole DGI download again." : ""; },
                delegate { return RtWanted() ? RtGpuNotice() : ""; },
                RtMemoryNotice,
                delegate { return (RtWanted() && modDisabled) ? "The mod is turned off (Game page), so ray tracing won't run." : ""; },
                delegate
                {
                    if (!RtWanted() || modDisabled || !IsGameFolder(txtFolder.Text)) return "";
                    return InstalledEffectsBuild(txtFolder.Text) == 0
                        ? "The mod files in the game folder are older than this launcher. Click \"Install / update mod files\" (Game page) so ray tracing can start."
                        : "";
                },
                delegate
                {
                    return (RtWanted() && chkRtGi.Checked && !chkUpscale.Checked)
                        ? "Ray-traced global illumination needs DLSS / FSR upscaling on (Upscaling page), so it won't run."
                        : "";
                },
                delegate
                {
                    return (RtWanted() && cmbRtView.SelectedIndex == 0 && cmbRtSpecOcc.SelectedIndex == 1)
                        ? "Reflections shown is Game's own, so specular occlusion (part of the ray-traced reflections) is paused too."
                        : "";
                });

            AddPage("Global Illumination");
            chkGi = AddFeature("Screen-space GI (SSGI)",
                "Adds bounce light and colour bleeding from what is on screen. Needs DLSS / FSR upscaling on. Costs GPU time: try Low quality or Half resolution on slower cards.");
            GreyWhen(RtReplacesSsgi);
            cmbGiQuality = AddComboRow("Quality", new string[] { "Low", "Medium", "High", "Ultra" },
                "More directions and samples per pixel: smoother and more accurate, but slower. CORTAO (Method) traces Low 6, Medium 10, High 16, Ultra 24 samples per pixel at native resolution; below native it takes more on its own, where its noise shows most: twice as many at 50%, at most 32.", false, null);
            cmbGiRes = AddComboRow("Resolution", new string[] { "Full", "Half" },
                "Half traces the bounce light at half the render resolution: about a quarter of the cost, but softer and noisier (especially CORTAO at low render scales). Default Full.", false, null);
            numGiIntensity = AddNumRow("Bounce intensity (%)", 0, 400, 5, 0,
                "Strength of the bounced light. Default 115.", false, null);
            cmbGiMethod = AddComboRow("Method", new string[] { "Visibility Bitmask", "GT-VBGI", "CORTAO" },
                "Visibility Bitmask: the original tracer, faster. GT-VBGI: cosine-weighted, more physically accurate bounce light and automatic object thickness (Object thickness becomes its upper limit; try 1-2 m). Costs about 1-2.5 ms more (more at Full resolution). Both look alike at the same intensity. CORTAO: 16 cosine-weighted rays per pixel using the normals of the surfaces it samples; does not use Object thickness.",
                true, null);
            cmbGiNormals = AddComboRow("Surface normals", new string[] { "Rebuilt from depth", "Game normals" },
                "Game normals uses the game's own surface normals where it has them (reflective surfaces) and depth-rebuilt normals elsewhere. Needs FidelityFX SSSR reflections on; otherwise rebuilt normals are used. Small visual difference.",
                true, null);
            numGiBounce = AddNumRow("Second bounce (%)", 0, 100, 5, 0,
                "Lets bounce light bounce again, filling corners and indirectly lit rooms. Default 100.", true, null);
            numGiFade = AddNumRow("Distance fade (m)", 0, 300, 10, 0,
                "Fades the bounce light out with distance: full strength up to half of this value, none at it. Far surfaces are only a few pixels wide, so their GI can look like a glow around lights; lower this if distant dark scenes look hazy. 0 = no fade. Default 300.", true, null);
            numGiBounceLimit = AddNumRow("Bounce limit (%)", 0, 1000, 25, 0,
                "Caps the added bounce light at this percentage of the pixel's own brightness, so dark areas are not lifted by bright lamps or rain highlights nearby. Lower is stricter. 0 = no limit. Default 1000.", true, null);
            numGiRadius = AddNumRow("Radius (m)", 0.25m, 5m, 0.25m, 2,
                "How far light can travel between surfaces, in metres. Larger reaches further but is noisier. Default 1.5.", true, null);
            numGiThickness = AddNumRow("Object thickness (m)", 0.05m, 4m, 0.05m, 2,
                "How thick objects are assumed to be behind what the camera sees. Lower lets light pass behind thin objects. Default 0.3.", true, null);
            numGiAo = AddNumRow("GI ambient occlusion (%)", 0, 100, 5, 0,
                "Darkens creases and contact areas on top of the game's own AO, so keep it low. Not used while improved ambient occlusion is on. Default 0.", true,
                delegate { return !(chkAo != null && chkAo.Checked); });
            numGiSmooth = AddNumRow("Temporal smoothing (%)", 0, 95, 5, 0,
                "How much of the previous frames is kept. Higher is calmer but can trail behind fast movement. Default 95.", true, null);
            cmbGiDenoise = AddComboRow("Denoise mode", new string[] { "Full", "Light", "Off" }, DenoiseModeTip, true, null);
            cmbGiDenoiser = AddComboRow("GI denoiser", new string[] { "Standard", "SVGF" },
                "Experimental, still being tested. Standard: the temporal smoothing plus the spatial filter set by Denoise mode. SVGF: a variance-guided filter that measures how noisy each pixel's GI still is and blurs only as much as needed, along surfaces and never across edges: calmer GI in dark rooms and at night, with detail kept where the GI is already clean. Costs a little more. Default SVGF.", true, null);

            // Material colours (SSGIGameAlbedo) have no switch since the Dec 5 2026 menu cleanup (the author: part of the
            // intended look): the mod turns them on when GI, contact shadows or coloured bounce is on at start.

            // Contact shadows (Bend Studio screen-space shadows). Experimental, off by default.
            // Its own card on this page, like the overlay, where Contact Shadows follows Global Illumination.
            chkContact = AddFeature("Contact shadows (experimental)",
                "Experimental. Adds fine sun shadows where the game's shadow maps are too coarse: under shoes, in folds of clothing, behind small objects (Bend Studio's screen-space shadows). Works only outdoors where the game has sun shadows. Needs DLSS / FSR upscaling on. Default Off.");
            numContactStrength = AddNumRow("Strength (%)", 0, 100, 5, 0,
                "How much of its sunlight a pixel in contact shadow loses. 100 takes all of it (the sky and bounce light stay). Only where the game's own shadow map lets the sun in. Default 100.", false, null);
            cmbContactLength = AddComboRow("Length", new string[] { "Short", "Medium", "Long" },
                "How far each pixel looks toward the sun for something that blocks it (30, 60 or 120 pixels at render resolution). Longer catches bigger shadows and costs more. Default Medium.",
                false, null);
            cmbContactFilter = AddComboRow("Flicker filter", new string[] { "Off", "On" },
                "Smooths the contact shadows over a few frames, so their edges don't flicker and a shadow can't pop in or out in a single frame. Costs a little GPU time. Default On.",
                false, null);
            cmbContactLamps = AddComboRow("Lamp shadows", new string[] { "Off", "On" },
                "Experimental. Contact shadows for the game's lamps too (ceiling lights, street lights, spotlights, signs), indoors and at night, not just the sun: " +
                "a short ray toward the two brightest lamps on each pixel darkens it where something blocks them (under a cup on a lit table). " +
                "Faces, hands and lamps the game already shadows are left to the game. Default Off.",
                false, null);
            cmbContactGlass = AddComboRow("Shadows before glass", new string[] { "Off", "On" },
                "Experimental. Keeps contact shadows (and lamp shadows) off glass, holograms, smoke, sparks and the game's reflections: only solid surfaces get darker. " +
                "Costs one picture copy per frame. Needs a game restart. Default On.",
                true, null);

            // Skin controls (effects add-on): adjust the game's own skin scattering passes.
            // Experimental, still being tested in game. All defaults = the game's look.
            AddBlock("Skin (experimental)", "", false);
            numSkinDetail = AddNumRow("Skin detail (%)", 0, 100, 5, 0,
                "Experimental, still being tested. Detroit softens skin by blurring the light on it (subsurface scattering), which also blurs away pores, wrinkles and fine bumps and can look waxy. Skin detail brings back part of the unblurred light, more in green and blue than in red, as in measured real skin. 0 is the game's look. Default 0.", false, null);
            numSkinSoftness = AddNumRow("Skin softness (%)", 25, 200, 5, 0,
                "Experimental, still being tested. How far light spreads under the skin: the width of the game's skin blur. 100 is the game's. Lower keeps faces crisper but harder; higher looks softer and more translucent. Default 100.", false, null);
            numSkinShine = AddNumRow("Skin shine (%)", 0, 200, 5, 0,
                "Experimental, still being tested. Strength of the highlights on skin. 100 is the game's. Lower for drier, matte skin; higher for oily or wet skin. Default 100.", false, null);
            cmbSkinQuality = AddComboRow("Skin quality", new string[] { "Game", "High" },
                "Experimental, still being tested. High takes twice as many samples when the game softens skin (13 instead of 7 per pass, same softness), for smoother faces with less grain and no faint double edges, most visible at low render scales. Costs a little GPU time on skin only. Default Game.", false, null);
            numSkinBleed = AddNumRow("Skin colour bleed (%)", 0, 100, 5, 0,
                "Experimental, still being tested. Lets part of the skin's own colour spread under the surface with the light, as in real skin: lips, freckles, stubble and blush blend slightly softer and warmer at their edges. 0 is the game's look (all colour stays sharp on top); 100 splits it evenly before and after the scattering. Default 0.", false, null);

            FooterGi();
            AddPage("Reflections");
            chkSssr = AddFeature("FidelityFX SSSR reflections",
                "Replaces the game's screen-space reflections with AMD FidelityFX hierarchical tracing: cleaner, more stable reflections on wet streets and polished floors. If something is not supported the game's own reflections are used. Also needed for SSGI's game normals.");
            GreyWhen(RtReplacesSssr);
            numSssrRays = AddNumRow("Rays per pixel", 1, 16, 1, 0,
                "More rays average out the noise on rough surfaces but cost more. Edges get extra rays automatically. Above 4 is for experiments and can be slow. Default 2.", false, null);
            numSssrIntensity = AddNumRow("Intensity (%)", 0, 200, 10, 0,
                "Strength of the screen-space reflections. Default 100.", false, null);
            numSssrThickness = AddNumRow("Surface thickness (%)", 1, 100, 1, 0,
                "How far behind a surface a ray may pass and still count as a hit, relative to its distance. Too low leaves holes; too high smears reflections of thin objects. Default 4.", true, null);
            numSssrSteps = AddNumRow("Max trace steps", 16, 256, 16, 0,
                "Upper limit on tracing steps per ray. Higher finds more distant hits but costs more. Default 128.", true, null);
            cmbSssrShortcuts = AddComboRow("Roughness shortcuts", new string[] { "Off", "On" },
                "Experimental, for more fps. Skips tracing work that doesn't show: rough (blurry) surfaces search with fewer steps and get no extra edge rays, " +
                "and mirror-like surfaces trace one ray instead of two where both would land on the same pixel. Should look the same. Default On.",
                true, null);
            cmbSssrEarlyExit = AddComboRow("Early exit", new string[] { "Off", "On" },
                "Experimental, for more fps (about 1.5 ms at the Eden Club on an RTX 4060). As in AMD's own reflections: when only a few rays " +
                "of a group are still searching on a non-mirror surface, the group stops, and those rays count only if they ended on a " +
                "surface. Looked the same in tests. Default Off.",
                true, null);
            cmbSssrUnflagged = AddComboRow("Reflect unflagged surfaces", new string[] { "Off", "On" },
                "Also traces reflections on surfaces the game does not mark for screen-space reflections, for example wet container roofs, which normally only get its baked cubemap. Uses a normal rebuilt from depth and an assumed smooth surface where the game gave no roughness. May add reflections where the game has none. Default On.", false, null);
            cmbSssrUnflaggedRays = AddComboRow("Unflagged rays", new string[] { "1", "Same as rays per pixel" },
                "How many rays the surfaces from Reflect unflagged surfaces get. 1 traces a single ray there and counts it twice: about half the cost of those surfaces (with Cache on unflagged surfaces, half the cache lookups too), with a little more noise that the denoiser and DLSS smooth over frames. Same as rays per pixel uses your Rays per pixel setting there as well. The surfaces the game marks for reflections always use Rays per pixel. Default 1.",
                true, delegate { return cmbSssrUnflagged != null && cmbSssrUnflagged.SelectedIndex == 1; });
            cmbSssrDenoiser = AddComboRow("Reflection denoiser", new string[] { "Game", "FidelityFX" },
                "Experimental. Game keeps the game's own reflection filters. FidelityFX replaces the game's temporal reflection filter with the AMD FidelityFX Reflection Denoiser (reprojection, edge-aware blur and history clamping), for cleaner, steadier reflections on rough and glossy surfaces. Costs about 1.3 ms on an RTX 4060. While Compare split is on, the game's filters are used. Default FidelityFX.", false, null);
            numSssrDenoiseStability = AddNumRow("Denoiser stability (%)", 0, 100, 5, 0,
                "How much last frame's reflection is trusted. Higher is smoother and steadier but can leave faint trails behind moving reflections; lower reacts faster but shows more noise. Default 100 (AMD's own is 70).", true,
                delegate { return cmbSssrDenoiser != null && cmbSssrDenoiser.SelectedIndex == 1; });
            numSssrDenoiseSharpness = AddNumRow("Denoiser sharpness (%)", 0, 100, 5, 0,
                "Keeps reflections sharper: smooth, mirror-like surfaces (puddles, wet streets, polished floors) get less blur, and last frame's reflection is reused with a sharper filter. Rough surfaces keep the full denoise. 0 is AMD's filter unchanged; higher values can bring back some noise on smooth surfaces. Default 100.", true,
                delegate { return cmbSssrDenoiser != null && cmbSssrDenoiser.SelectedIndex == 1; });
            AddBlock("Experimental", "", false);
            GreyWhen(RtReplacesSssr);   // the reflection cache is part of SSSR
            cmbSssrCache = AddComboRow("Reflection cache", new string[] { "Off", "On" },
                "Experimental, and it can cost a lot of GPU time. Remembers what earlier frames showed (including characters) so reflections that leave the screen or point back towards the camera still show the scene instead of the game's blurry baked cubemap. Default Off.", false, null);
            cmbSssrCacheUnflagged = AddComboRow("Cache on unflagged surfaces", new string[] { "Off", "On" },
                "Off: surfaces traced through Reflect unflagged surfaces keep the game's baked cubemap wherever the screen trace misses, so distant reflections such as a lit container stack on a wet roof stay. On: the reflection cache also fills those misses, which can replace the cubemap with a darker or less accurate colour. Default On.",
                true, delegate { return cmbSssrCache != null && cmbSssrCache.SelectedIndex == 1 && cmbSssrUnflagged != null && cmbSssrUnflagged.SelectedIndex == 1; });
            cmbSssrCacheQuality = AddComboRow("Cache quality", new string[] { "Performance", "Quality", "Ultra" },
                "Performance: 512x512 cache, softest. Quality: 1024x1024. Ultra: 2048x2048, sharpest, costs the most GPU time. Video memory: Performance 13 MB, Quality 52 MB, Ultra 208 MB. Default Quality.",
                false, delegate { return cmbSssrCache != null && cmbSssrCache.SelectedIndex == 1; });
            numSssrCacheStrength = AddNumRow("Cache strength (%)", 0, 100, 5, 0,
                "How strongly cached reflections replace the game's cubemap. Default 100.", true,
                delegate { return cmbSssrCache != null && cmbSssrCache.SelectedIndex == 1; });
            cmbSssrCacheLookups = AddComboRow("Cache lookups", new string[] { "Every ray", "Once per pixel" },
                "Experimental, for more fps. Every ray: each ray the screen trace cannot finish looks the cache up along its own direction. Once per pixel: only a pixel's first such ray looks it up and its other rays reuse that result. Looking the cache up is the most expensive part of a ray, so this can save a lot of trace time; rough cached reflections get a little less blur. Default Once per pixel.",
                true, delegate { return cmbSssrCache != null && cmbSssrCache.SelectedIndex == 1; });
            cmbSssrCacheSharp = AddComboRow("Cache filtering", new string[] { "Smooth", "Sharp" },
                "Smooth blends neighbouring cache texels: soft, and it hides small gaps. Sharp reads only the nearest texel, so cached reflections are crisper but can look blocky or have small holes. Default Sharp.",
                true, delegate { return cmbSssrCache != null && cmbSssrCache.SelectedIndex == 1; });
            cmbSssrCacheLayers = AddComboRow("Cache layers", new string[] { "1", "2" },
                "1: remembers only the nearest surface in each direction. 2: also remembers the surface behind it, so reflections passing behind people or pillars still find the wall behind them. Doubles the cache's video memory and adds GPU time. Default 1.",
                false, delegate { return false; });  // hidden: the mod always uses one cache layer
            cmbSssrCacheLifetime = AddComboRow("Cache lifetime", new string[] { "Limited", "Until overwritten" },
                "Limited: what went off screen is forgotten after Cache memory frames. Until overwritten: it is kept until that spot is seen again showing something else. Keeps the most of a room, but someone who walked away while off screen can stay in reflections until you look there again. Default Limited.",
                true, delegate { return cmbSssrCache != null && cmbSssrCache.SelectedIndex == 1; });
            numSssrCacheAge = AddNumRow("Cache memory (frames)", 30, 1800, 30, 0,
                "How many frames something that went off screen stays in the cache when the lifetime is Limited. Longer keeps more of the room, but moving people can leave stale reflections. Default 300.", true,
                delegate { return cmbSssrCache != null && cmbSssrCache.SelectedIndex == 1 && cmbSssrCacheLifetime != null && cmbSssrCacheLifetime.SelectedIndex == 0; });
            cmbSssrCache.SelectedIndexChanged += delegate { Relayout(); };
            cmbSssrUnflagged.SelectedIndexChanged += delegate { Relayout(); };
            cmbSssrDenoiser.SelectedIndexChanged += delegate { Relayout(); };
            cmbSssrCacheLifetime.SelectedIndexChanged += delegate { Relayout(); };

            // Cubemap reflections (effects add-on): work with or without the SSSR replacement.
            // Experimental, still being tested in game.
            AddBlock("Cubemap reflections (experimental)", "", false);
            cmbCubeOcclusion = AddComboRow("Cubemap occlusion", new string[] { "Off", "On" },
                "Experimental, still being tested. Where screen-space reflections find nothing, Detroit shows a baked cubemap: a picture of the surroundings taken without people, furniture or small objects, so reflections can glow where something nearby should block them (under cars, around feet, in corners). On darkens the cubemap reflection there, using a short check of the depth buffer in the reflected direction. Works with or without FidelityFX SSSR. Default Off.", false, null);
            numCubeOccStrength = AddNumRow("Occlusion strength (%)", 0, 100, 5, 0,
                "How much of the blocked cubemap reflection is removed. 100 removes all of it. Default 100.", false,
                delegate { return cmbCubeOcclusion != null && cmbCubeOcclusion.SelectedIndex == 1; });
            numCubeOccRadius = AddNumRow("Occlusion radius (m)", 0.25m, 3m, 0.25m, 2,
                "How far from a surface something can be and still block its cubemap reflection, in metres. Larger also darkens reflections next to walls and big objects; smaller keeps it to contact areas. Default 1.", false,
                delegate { return cmbCubeOcclusion != null && cmbCubeOcclusion.SelectedIndex == 1; });
            cmbCubeHardening = AddComboRow("Contact hardening", new string[] { "Off", "On" },
                "Experimental, still being tested. Detroit blurs a cubemap reflection by roughness as if every surface stood where the cubemap was taken, usually the middle of the room. Real reflections get sharper where a surface comes close to what it reflects, like a polished floor next to a wall. On picks a sharper cubemap blur the closer a surface is to the wall it reflects. Only semi-glossy surfaces change; mirror-like and rough ones stay as they are. Usually subtle. Default Off.", false, null);
            numCubeHardStrength = AddNumRow("Hardening strength (%)", 0, 100, 5, 0,
                "100 sharpens by the full amount the distances call for; lower blends back toward the game's own blur. Default 100.", false,
                delegate { return cmbCubeHardening != null && cmbCubeHardening.SelectedIndex == 1; });
            cmbCubeOcclusion.SelectedIndexChanged += delegate { Relayout(); };
            cmbCubeHardening.SelectedIndexChanged += delegate { Relayout(); };

            FooterReflections();
            AddPage("Ambient Occlusion");
            chkAo = AddFeature("Improved ambient occlusion",
                "Replaces the game's HBAO with Intel's XeGTAO, CORTAO or GT-VBAO ambient occlusion, handed to the game's lighting, which uses it exactly like its own: in full on ambient light, and a third as strongly on sunlight and lamps. If something is not supported the game's AO is used.");
            GreyWhen(RtReplacesAo);
            cmbAoMethod = AddComboRow("Method", new string[] { "XeGTAO", "CORTAO", "GT-VBAO" },
                "XeGTAO: Intel's ground-truth AO, faster. CORTAO: raytraced circular-occluder AO, costs about 4 ms more at Ultra on an RTX 4060 at 3440x1440 and looks softer at large radii. GT-VBAO: visibility-bitmask AO with automatic occluder thickness, so thin objects stay thin and there are no dark halos behind them; costs a little more than XeGTAO. At a small radius and the same Strength they look alike. Default XeGTAO.", false, null);
            cmbAoQuality = AddComboRow("Quality", new string[] { "Low", "Medium", "High", "Ultra" },
                "XeGTAO: directions and steps per pixel (Low 1x2, Medium 2x2, High 3x3, Ultra 9x3). CORTAO: samples per pixel (Low 4, Medium 8, High 12, Ultra 24) at native resolution; below native it takes more on its own, where its noise shows most: twice as many at 50%, at most 32. Higher is less noisy and costs more. Default High.", false, null);
            numAoRadius = AddNumRow("Radius (m)", 0.1m, 3m, 0.05m, 2,
                "How far around each point occluders are searched, in metres. Larger gives broader shading in corners. Default 0.6.", false, null);
            numAoStrength = AddNumRow("Strength (%)", 0, 300, 10, 0,
                "How dark occluded areas get. 100 is each method's default; the same number is stronger on XeGTAO than on CORTAO at large radii.", true, null);
            cmbAoDenoise = AddComboRow("Denoise mode", new string[] { "Full", "Light", "Off" }, DenoiseModeTip, true, null);
            cmbAoTemporal = AddComboRow("Temporal filter", new string[] { "Off", "On" },
                "Experimental. Blends each pixel's AO with the last few frames, lined up with the game's own camera, so the AO's noise and shimmer settle, " +
                "most of all while you move. Moving characters and camera cuts start fresh. Can make a lower Quality look as smooth as a higher one. Default On.",
                false, null);
            cmbAoSkip = AddComboRow("Skip the game's AO", new string[] { "Off", "On" },
                "Saves GPU time. While this AO replaces the game's, the game still works out its own AO first and throws it away. On skips that work. " +
                "If this AO can't run, the game's runs as before. Needs a game restart. Default On.",
                true, null);
            lastRow.KeepWhenGreyed = true;   // ray-traced AO uses it too

            // Coloured bounce (effects add-on, AOColorBounce): works on the game's AO and on the improved one.
            AddBlock("Coloured bounce (experimental)", "", false);
            cmbAoBounce = AddComboRow("Coloured bounce", new string[] { "Off", "On" },
                "Experimental. Light bounces around inside creases before it escapes, so creases in light-coloured surfaces stay brighter than plain AO makes them, " +
                "and the light that comes back takes the surface's colour (warm in a wooden corner, reddish in a brick joint). Dark surfaces hardly change. " +
                "Works with the game's AO or the improved one. Default Off.",
                false, null);
            cmbAoBounce.SelectedIndexChanged += delegate { Relayout(); };
            cmbGiDenoise.SelectedIndexChanged += delegate { if (cmbAoDenoise.SelectedIndex != cmbGiDenoise.SelectedIndex) cmbAoDenoise.SelectedIndex = cmbGiDenoise.SelectedIndex; };
            cmbAoDenoise.SelectedIndexChanged += delegate { if (cmbGiDenoise.SelectedIndex != cmbAoDenoise.SelectedIndex) cmbGiDenoise.SelectedIndex = cmbAoDenoise.SelectedIndex; };
            // XeGTAO switches the GI's own AO row on or off.
            chkAo.CheckedChanged += delegate { Relayout(); };
            FooterAo();

            // ================================================================ Depth of Field & Blur page
            // (named "Depth of Field" until Dec 3 2026, when the motion blur card joined it)
            AddPage("Depth of Field & Blur");
            AddBlock("Depth of field", "", false);
            cmbDofMode = AddComboRow("Depth of field", new string[] { "Vanilla", "Clean", "Cinematic" },
                "Vanilla is the game's own depth of field. Clean uses precise full-resolution blur boundaries instead of the game's blocky half-resolution ones. Cinematic is Clean plus the game's authored background bokeh shape. Default Clean.",
                false, null);
            cmbDofQuality = AddComboRow("Quality", new string[] { "Balanced", "High" },
                "Balanced keeps the game's original resolve. High adds a full-resolution 3x3 bridge for small blur, which removes the square steps on faces and hair. Default High.",
                false, delegate { return cmbDofMode != null && cmbDofMode.SelectedIndex > 0; });
            numDofFocus = AddNumRow("Focus distance (%)", 0, 200, 5, 0,
                "Scales the game's own focus distance. Default 100.", true,
                delegate { return cmbDofMode != null && cmbDofMode.SelectedIndex > 0; });
            numDofBlur = AddNumRow("Blur radius (%)", 0, 200, 5, 0,
                "Scales how large the blur gets. Default 100. Small steps work best.", true,
                delegate { return cmbDofMode != null && cmbDofMode.SelectedIndex > 0; });
            numDofFar = AddNumRow("Background bokeh (%)", 0, 200, 5, 0,
                "Strength of the blur behind the focus point. Default 100.", true,
                delegate { return cmbDofMode != null && cmbDofMode.SelectedIndex > 0; });
            numDofTransition = AddNumRow("Vanilla transition blend (%)", 0, 100, 5, 0,
                "Cinematic only. 0 keeps Clean's precise edge, 100 restores the game's authored bokeh coverage. Default 100.", true,
                delegate { return cmbDofMode != null && cmbDofMode.SelectedIndex == 2; });
            cmbDofMode.SelectedIndexChanged += delegate { Relayout(); };

            // Motion blur (effects add-on): the game's own blur, longer or shorter and made better. Saved with
            // the display settings, never part of a preset.
            AddBlock("Motion blur", "", false);
            cmbMbShutter = AddComboRow("Shutter", new string[] { "Game", "Camera", "Film 24 fps" },
                "How long the motion blur streaks are. Game: the game's own blur. Camera: like a real camera at the frame rate you play at, so higher frame rates blur less " +
                "(with frame generation, it follows the frame rate you see). Film 24 fps: the longer blur of a cinema camera, the same at any frame rate. Default Game.",
                false, null);
            cmbMbQuality = AddComboRow("Quality", new string[] { "Game", "Improved" },
                "Game: the game's own blur, made at half resolution. Improved: full resolution with more samples, for smoother streaks and clean edges around moving people " +
                "(the background doesn't smear over them). Costs a little more GPU time while the picture moves. Default Game.",
                false, null);
            cmbMbEven = AddComboRow("Even blur on wide screens", new string[] { "Off", "On" },
                "The sides of the picture are stretched, so when the camera turns they move faster on screen and blur more than the middle (up to about 1.4x on 21:9). " +
                "On blurs the whole screen evenly; the middle stays as it was. Default On.",
                false, null);
            FooterDof();

            // ================================================================ HDR page
            AddPage("HDR");
            AddBlock("Output", "", false);
            cmbOutputMode = AddComboRow("Output mode", new string[] { "Auto", "SDR", "HDR10" },
                "Auto follows Detroit's native Vulkan swapchain. SDR and HDR10 select the matching shader path but do not switch Windows HDR. Use SDR with Windows HDR off, or HDR10 with Windows HDR on and Auto HDR / RTX HDR off. Default Auto.", false, null);
            cmbToneMap = AddComboRow("Tone mapper", new string[] { "Vanilla", "RenoDRT", "PsychoV-17", "PsychoV-22", "PsychoV-24" },
                "Vanilla is the game's own look. RenoDRT and the PsychoV options are the HDR tone mappers. Default RenoDRT.", false, null);
            cmbPeakSource = AddComboRow("Peak brightness source", new string[] { "Auto", "Manual" },
                "Auto reads the monitor's maximum luminance (DXGI MaxLuminance) for the monitor containing Detroit's window. Manual uses the value below. Default Auto.", false, null);
            numPeakNits = AddNumRow("Peak brightness (nits)", 48, 4000, 50, 0,
                "Manual peak brightness in nits. Only used when the peak brightness source is Manual. Default 1000.", false,
                delegate { return cmbPeakSource != null && cmbPeakSource.SelectedIndex == 1; });
            numGameNits = AddNumRow("Game brightness (nits)", 48, 500, 1, 0,
                "Brightness of diffuse white in the game picture. Default 203.", false, null);
            numUiNits = AddNumRow("UI brightness (nits)", 48, 500, 1, 0,
                "Brightness of the game's menus and HUD. The game only shows this setting while its UI path is active. Default 203.", false, null);
            cmbPeakSource.SelectedIndexChanged += delegate { Relayout(); };
            cmbToneMap.SelectedIndexChanged += delegate { Relayout(); };

            AddBlock("Colour grading", "", false);
            numExposure = AddNumRow("Exposure", 0, 2, 0.05m, 2, "Overall brightness of the picture. Default 1.00.", false, null);
            numHighlights = AddNumRow("Highlights", 0, 100, 1, 0, "Brightness of the bright parts. 50 is neutral.", false, null);
            numShadows = AddNumRow("Shadows", 0, 100, 1, 0, "Brightness of the dark parts. 50 is neutral.", false, null);
            numContrast = AddNumRow("Contrast", 0, 100, 1, 0, "50 is neutral.", false, null);
            numSaturation = AddNumRow("Saturation", 0, 100, 1, 0, "50 is neutral.", false, null);
            numSceneGrade = AddNumRow("Scene grading (%)", 0, 100, 5, 0,
                "Strength of Detroit's original scene colour grading. Default 100.", false, null);
            numHighSat = AddNumRow("Highlight saturation", 0, 100, 1, 0,
                "Saturation of the bright parts. 50 is neutral. Used by Vanilla and RenoDRT.", false,
                delegate { return cmbToneMap != null && cmbToneMap.SelectedIndex < 2; });
            numBlowout = AddNumRow("Blowout", 0, 100, 1, 0,
                "Used by Vanilla and RenoDRT. Default 0.", false,
                delegate { return cmbToneMap != null && cmbToneMap.SelectedIndex < 2; });
            numFlare = AddNumRow("Flare", 0, 100, 1, 0,
                "Used by Vanilla and RenoDRT. Default 0.", false,
                delegate { return cmbToneMap != null && cmbToneMap.SelectedIndex < 2; });
            numCone = AddNumRow("Cone response", 0, 100, 1, 0,
                "Controls the PsychoV cone response shaping. Default 50.", false,
                delegate { return cmbToneMap != null && cmbToneMap.SelectedIndex >= 2; });
            chkExpMatch = AddToggleRow("Exposure match",
                "Matches PsychoV's 18% gray anchor to Detroit's neutral scene-grading output. Default on.");
            numSlope = AddNumRow("Vanilla HDR slope (%)", 0, 100, 5, 0,
                "Blends the PsychoV cone response from native to Detroit's neutral scene-grading slope. Default 100.", false,
                delegate { return cmbToneMap != null && cmbToneMap.SelectedIndex >= 2; });
            // The Exposure match toggle belongs with the PsychoV rows only.
            {
                Row em = null;
                foreach (Row r in rows) if (r.Panel == chkExpMatch.Parent) em = r;
                if (em != null) { em.Applies = delegate { return cmbToneMap != null && cmbToneMap.SelectedIndex >= 2; }; }
            }
            chkExpMatch.CheckedChanged += delegate { OnSettingChanged(); };
            numFilmGrain = AddNumRow("Film grain (%)", 0, 200, 5, 0,
                "Strength of the game's film grain. 100 is the game's own look, 0 removes the grain, 200 doubles it. Default 100.", false, null);

            // Looks (core add-on, Dec 3 2026): colour looks on top of the grading. Display settings.
            AddBlock("Looks", "", false);
            numLookFilm = AddNumRow("Film print (%)", 0, 100, 5, 0,
                "Cinematic. The response of cinema print film: deeper shadows that lean slightly cool, warm creamy highlights, rich colours that get darker rather than neon, " +
                "greens that lean olive. Mid brightness stays the game's. Needs HDR and a tone mapper other than Vanilla. 0 is off. Default 0.", false, null);
            numLookNatural = AddNumRow("Natural (%)", 0, 100, 5, 0,
                "Lifelike. Very bright coloured lights (neon, lamps, signs) fade towards white as they get brighter, as on a real camera or to your eye, instead of staying neon. " +
                "The deepest shadows lose a little colour. Skin and mid-tones are untouched. Needs HDR and a tone mapper other than Vanilla. 0 is off. Default 0.", false, null);
            numLookNight = AddNumRow("Night vision (%)", 0, 100, 5, 0,
                "Lifelike. In real darkness your eyes lose colour and what is left looks blue-grey; reds go dark first. Follows the game's own light level for every pixel, " +
                "so only dark places change: a lit lamp keeps its colour while the shadows around it lose theirs. Daylight is untouched. 0 is off. Default 0.", false, null);
            numLookHalation = AddNumRow("Halation (%)", 0, 100, 5, 0,
                "Cinematic. A thin warm red-orange glow around bright edges (lamps, neon, bright windows), as real film gives. Tighter and warmer than bloom, " +
                "and only around the brightest parts. 0 is off. Default 0.", false, null);
            AddWarnRow(delegate
            {
                return ((numLookFilm.Value > 0 || numLookNatural.Value > 0) && cmbToneMap.SelectedIndex == 0)
                    ? "Film print and Natural need a tone mapper other than Vanilla (Output card above)."
                    : "";
            });
            numLookFilm.ValueChanged += delegate { Relayout(); };
            numLookNatural.ValueChanged += delegate { Relayout(); };

            AddBlock("Bloom", "", false);
            numBloomStrength = AddNumRow("Bloom strength (%)", 0, 500, 10, 0,
                "How strongly bright lights glow. 100 is the game's own look, 0 turns bloom off, 500 is five times the game's glow. The game's own bloom is faint, so lowering the threshold usually makes a bigger difference. Default 100.", false, null);
            numBloomThreshold = AddNumRow("Bloom threshold (%)", 0, 100, 5, 0,
                "How bright something must be before it glows. 100 is the game's own value, where only the brightest lights glow. Lower lets more of the picture glow, for a stronger and softer look; near 0 almost everything glows. Default 100.", false,
                delegate { return numBloomStrength != null && numBloomStrength.Value > 0; });
            numBloomSize = AddNumRow("Bloom size (%)", 75, 200, 5, 0,
                "How far the glow spreads around a light. 100 is the game's own size. Smaller keeps the glow tighter; larger makes it wider and softer. It stops at 75 because smaller sizes turn the glow blocky. Default 100.", false,
                delegate { return numBloomStrength != null && numBloomStrength.Value > 0; });
            numBloomStrength.ValueChanged += delegate { Relayout(); };

            AddBlock("Sharpening", "", false);
            cmbCas = AddComboRow("CAS", new string[] { "Vanilla", "Off", "RenoDX Strength" },
                "Vanilla restores Detroit's original 300-nit-clamped CAS for reference. Off disables sharpening. RenoDX Strength keeps HDR headroom. Default RenoDX Strength.", false, null);
            numCasStrength = AddNumRow("CAS strength", 0, 100, 5, 0, "HDR-safe CAS sharpening strength. Default 100.", false,
                delegate { return cmbCas != null && cmbCas.SelectedIndex == 2; });
            cmbCas.SelectedIndexChanged += delegate { Relayout(); };

            // ================================================================ Ultrawide page
            AddPage("Ultrawide");
            AddBlock("Aspect ratio", "", false);
            cmbAspect = AddComboRow("Aspect ratio", new string[] { "Vanilla 16:9", "Auto (Ultrawide)" },
                "Auto expands the game render to the Vulkan swapchain ratio and keeps the complete Scaleform UI at its 16:9 visual size. Default Auto.", false, null);
            Block secUw = AddBlock("About ultrawide", "", false);
            secUw.FixedHeight = S(112);
            Label uwNote = AddLabelTo(secUw.Card, "", "dim", 18, 48, 660, 56);
            uwNote.TextAlign = ContentAlignment.TopLeft;
            uwNote.Text = "Ultrawide only works on the Steam (Build 12158144) and Epic Games Store versions of the game. " +
                "At 3440x1440, Auto renders a 43:18 scene with a centred 16:9-size UI.";
            secUw.OnResize = delegate(int w) { uwNote.Width = w - S(36); };

            // ================================================================ Tools page
            AddPage("Tools");
            AddBlock("Maintenance", "", false);
            btnReset = AddButtonRow("Mod settings", "Reset to defaults", BtnKind.Normal);
            btnReset.Click += delegate { ResetDefaults(); };
            tips.SetToolTip(btnReset, "Puts every mod setting back to its default value.");
            btnClearSaved = AddButtonRow("Saved RenoDX presets", "Clear all saved RenoDX settings...", BtnKind.Danger);
            btnClearSaved.Click += delegate { ClearSavedSettings(); };
            tips.SetToolTip(btnClearSaved, "Deletes every saved RenoDX preset from the game's ReShade.ini (a backup copy is made first), so any old preset is gone and the mod starts from defaults.");

            AddBlock("Compare", "", false);
            numCompareSplit = AddNumRow("Compare split (%)", 0, 95, 5, 0,
                "0 = off. Otherwise the game's own look is kept left of this position (percent of the screen width) and the mod's effects are shown to the right, in the same frame. Covers global illumination, reflections and ambient occlusion; depth of field is not split. Leave at 0 for normal play. Default 0.", true, null);
            cmbCompareKey = AddComboRow("Comparison screenshot key", new string[] { "Off", "F9", "F11", "F12" },
                "In game, press this key once to save a Mod and a Vanilla screenshot of the same spot, about half a second apart. Stand still while it captures. Default F9.", true, null);
            cmbModKey = AddComboRow("Mod / Vanilla key", new string[] { "Off", "F9", "F11", "F12", "End", "Delete", "Insert" },
                "Press this key while playing to switch all of DGI's effects off (Vanilla) and on again (Mod), to compare, ray-traced ones included. " +
                "Vanilla turns off GI, reflections, AO, contact shadows, skin, cubemap reflections, depth of field, motion blur, looks, bloom, film grain and sharpening, " +
                "so the picture is the game's own. What stays: HDR output and its tone mapping, DLSS / FSR upscaling, frame generation, ultrawide, and the options that only apply " +
                "at game start (Texture sharpness, Jitter pattern, Beyond Ultra). Your saved settings don't change. Ignored if it is the same key as the comparison screenshot key. Default Off.",
                true, null);

            AddBlock("Appearance", "", false);
            Panel accentRow = AddRow("Accent colour", false, null);
            accentPicker = new AccentPicker();
            accentPicker.Colors = Theme.AccentChoices;
            accentPicker.Selected = Theme.Accent;
            accentPicker.SetBounds(S(222), S(2), S(340), S(30));
            accentPicker.AccessibleName = "Accent colour";
            accentPicker.Picked += delegate { SetAppearance(Theme.Surface, accentPicker.Selected); };
            accentPicker.CustomClicked += delegate { PickCustomColour(); };
            accentRow.Controls.Add(accentPicker);
            tips.SetToolTip(accentPicker, "Pick the colour used for switches, sliders and highlights. The last dot lets you choose any colour.");
            Panel surfaceRow = AddRow("Background", false, null);
            cmbSurface = new Choice();
            int surfW;
            bool surfSeg = Choice.ShouldSegment(Theme.SurfaceNames, Font, S(340), out surfW);
            cmbSurface.Setup(Theme.SurfaceNames, surfSeg, surfW);
            cmbSurface.Height = S(30); cmbSurface.Left = S(222); cmbSurface.Top = S(2);
            if (!surfSeg) cmbSurface.Width = S(340);
            cmbSurface.AccessibleName = "Background";
            cmbSurface.SelectedIndex = Theme.Surface;
            cmbSurface.SelectedIndexChanged += delegate { SetAppearance(cmbSurface.SelectedIndex, Theme.Accent); };
            surfaceRow.Controls.Add(cmbSurface);

            Block secNew = AddBlock("What's new", "", false);
            secNew.FixedHeight = S(640);  // Dec 13 2026: 1.0.3's block grew from 5 to 10 lines
            Label whatsNew = AddLabelTo(secNew.Card, "", "dim", 18, 48, 660, 580);
            whatsNew.TextAlign = ContentAlignment.TopLeft;
            whatsNew.Text =
                "Version 1.0.3 - frame generation, fixes and ray tracing\r\n" +
                "Frame generation: NVIDIA multi frame generation, 2x to 6x (DLSS Frame Generation Multiplier; 2x as before).\r\n" +
                "MFG Unlocker: DGI can load your own MFGUnlocker.dll (off by default; not included with DGI).\r\n" +
                "DLSS: starts on the right graphics card handle, which fixes a crash with MFG Unlocker.\r\n" +
                "Camera cuts: upscaling, GI, contact shadows and frame generation reset exactly when the game does.\r\n" +
                "Global illumination: about 1.5 ms faster and about 340 MB less video memory.\r\n" +
                "Contact shadows: steadier, and a crash when leaving a level is fixed.\r\n" +
                "Reflections: optional Early Exit (faster, off by default); Cubemap Occlusion flickers less.\r\n" +
                "Night Vision look: steadier exposure.\r\n" +
                "Ray tracing (experimental): much less popping in reflections, better texture detail; new Glass Reflections, Material Shine and Soft Sun Shadows (all off by default).\r\n" +
                "Steam version: the Ultrawide menu crash fix, the longer upscaling jitter and Wider Culling now work on Steam too (new: please report problems).\r\n" +
                "Launcher: every in-game option now has a place here; safer installs (undone if something fails), steadier settings saving.\r\n" +
                "\r\n" +
                "Version 1.0.2 - launcher and Steam\r\n" +
                "Steam: the exe patch for render scales below 70% now also works on the Steam version (new: please report problems).\r\n" +
                "Presets page: a suggested preset for your PC, picked from your graphics card's video memory.\r\n" +
                "Game page: Make bug report saves one zip with the log, your settings and crash files for a bug report.\r\n" +
                "Ray tracing: a note when your card's video memory may run short with ray tracing and frame generation.\r\n" +
                "The launcher has its own icon and file details.\r\n" +
                "\r\n" +
                "Version 1.0.1 - fixes\r\n" +
                "Depth of field: Clean and Cinematic no longer blur the background while you walk around.\r\n" +
                "Ultrawide: the date cards and on-screen prompts are no longer cut off at the top and bottom.\r\n" +
                "Ultrawide: the aim box when scanning for clues sits on the clues again.\r\n" +
                "Frame generation: lines up with the picture when Aspect Ratio is Vanilla 16:9 on a wide screen.\r\n" +
                "\r\n" +
                "Version 1.0 - first public release\r\n" +
                "Upscaling: DLSS or FSR at any render scale, including Native AA.\r\n" +
                "Lighting: global illumination (three methods), better ambient occlusion, contact shadows, skin detail.\r\n" +
                "Reflections: FidelityFX reflections with a reflection cache, cubemap occlusion and contact hardening.\r\n" +
                "Ray tracing (experimental): ray-traced reflections, sun shadows, ambient occlusion and bounce light.\r\n" +
                "Frame rate: frame generation (experimental, AMD FSR or NVIDIA DLSS), a frame limit and Uncap FPS.\r\n" +
                "HDR and ultrawide support, colour looks, a cleaner depth of field, better motion blur and bloom controls.\r\n" +
                "Every effect starts Off: turn on what you like, or pick a preset (Quality, Balanced, Performance, Max).";
            // Dec 13 2026 review: the card's height follows the text at the window's width (a narrow window wraps more lines).
            secNew.OnResize = delegate(int w)
            {
                whatsNew.Width = w - S(36);
                Size need = TextRenderer.MeasureText(whatsNew.Text, whatsNew.Font, new Size(Math.Max(1, whatsNew.Width), int.MaxValue),
                    TextFormatFlags.WordBreak | TextFormatFlags.TextBoxControl);
                whatsNew.Height = need.Height + S(8);
                secNew.FixedHeight = whatsNew.Top + whatsNew.Height + S(12);
            };

            Block secCredits = AddBlock("Credits and licences", "", false);
            secCredits.FixedHeight = S(200);
            Label credits = AddLabelTo(secCredits.Card, "", "dim", 18, 50, 660, 140);
            credits.TextAlign = ContentAlignment.TopLeft;
            credits.Text =
                "Built on RenoDX and decoded-brain's Detroit RenoDX mod.\r\n" +
                "GT-VBGI and GT-VBAO: Musa, TinyTexel and bjornornorn.\r\n" +
                "CORTAO (GI and ambient occlusion): theagentd.\r\n" +
                "XeGTAO: Intel. Contact shadows: Bend Studio (Sony).\r\n" +
                "AMD FidelityFX: FSR 3.1, frame generation, SSSR, denoiser.\r\n" +
                "NVIDIA Streamline: DLSS frame generation.\r\n" +
                "Licence texts for all of these are in THIRD_PARTY_NOTICES.md.";
            secCredits.OnResize = delegate(int w) { credits.Width = w - S(36); };

            // ================================================================ Search page (not in the sidebar)
            AddPage("Search");
            searchIndex = pages.Count - 1;
            pages[searchIndex].Nav.Visible = false;
            navY -= S(40);
            secResults = AddBlock("Search results", "", false);
            secResults.FixedHeight = S(90);
            resultList = new ResultList();
            resultList.Font = Font;
            secResults.Card.Controls.Add(resultList);
            resultList.Picked += delegate(SearchItem it) { GoToResult(it); };
            lblNoResults = AddLabelTo(secResults.Card, "No settings match that search.", "dim", 18, 48, 500, 24);
            lblNoResults.Visible = false;
            secResults.OnResize = delegate(int w)
            {
                resultList.SetBounds(S(18), S(48), w - S(36), Math.Max(S(10), resultList.Items.Count * resultList.RowHeight));
            };

            CaptureDefaults();

            RefreshPresetList("");
            PreselectSuggestedIfFresh();
            contentHost.SizeChanged += delegate { Relayout(); };
            int lastPage = ToInt(Ini.Get(configPath, "Launcher", "LastPage", "0"), 0);
            ShowPage((lastPage >= 0 && lastPage < pages.Count) ? lastPage : 0);

            Rectangle area = Screen.PrimaryScreen.WorkingArea;
            ClientSize = new Size(Math.Min(S(1020), area.Width - S(40)), Math.Min(S(780), area.Height - S(80)));
            MinimumSize = new Size(Math.Min(S(800), area.Width), Math.Min(S(600), area.Height));
            RestoreWindow(area);
            Relayout();
            FormClosing += delegate { FlushPendingSave(); SaveWindow(); };   // Dec 10 2026 review: flush a waiting save
            Shown += delegate { ShowWelcome(); };
        }

        // ---- window position, size and last page are remembered
        void RestoreWindow(Rectangle area)
        {
            try
            {
                int w = ToInt(Ini.Get(configPath, "Launcher", "WinW", "0"), 0);
                int h = ToInt(Ini.Get(configPath, "Launcher", "WinH", "0"), 0);
                if (w >= MinimumSize.Width && h >= MinimumSize.Height && w <= area.Width && h <= area.Height)
                    ClientSize = new Size(w, h);
                string xs = Ini.Get(configPath, "Launcher", "WinX", "");
                string ys = Ini.Get(configPath, "Launcher", "WinY", "");
                if (xs.Length == 0 || ys.Length == 0) return;
                Point pt = new Point(ToInt(xs, 0), ToInt(ys, 0));
                Rectangle probe = new Rectangle(pt, new Size(Math.Min(Width, 300), Math.Min(Height, 120)));
                foreach (Screen sc in Screen.AllScreens)
                {
                    if (sc.WorkingArea.IntersectsWith(probe))
                    {
                        StartPosition = FormStartPosition.Manual;
                        Location = pt;
                        break;
                    }
                }
            }
            catch (Exception) { }
        }

        void SaveWindow()
        {
            try
            {
                if (WindowState != FormWindowState.Normal) return;
                Ini.SetMany(configPath, "Launcher", new List<string[]> {
                    new string[] { "WinX", Left.ToString() }, new string[] { "WinY", Top.ToString() },
                    new string[] { "WinW", ClientSize.Width.ToString() }, new string[] { "WinH", ClientSize.Height.ToString() },
                    new string[] { "LastPage", (CurrentPageIndex() == searchIndex ? prevPage : CurrentPageIndex()).ToString() } });
            }
            catch (Exception) { }
        }

        int CurrentPageIndex()
        {
            for (int i = 0; i < pages.Count; i++)
                if (pages[i].Panel.Visible) return i;
            return 0;
        }

        // Ctrl+1..9 jump to a page, Ctrl+PageUp / Ctrl+PageDown cycle through them, Ctrl+F searches, Esc cancels a question.
        protected override bool ProcessCmdKey(ref Message msg, Keys keyData)
        {
            if (keyData == Keys.Escape && confirmHost != null && confirmHost.Visible)
            {
                confirmBar.Cancel();
                return true;
            }
            if (keyData == (Keys.Control | Keys.F) && txtSearch != null)
            {
                txtSearch.Focus();
                txtSearch.SelectAll();
                return true;
            }
            int navCount = searchIndex >= 0 ? searchIndex : pages.Count;
            if ((keyData & Keys.Modifiers) == Keys.Control && navCount > 0)
            {
                Keys k = keyData & Keys.KeyCode;
                int cur = CurrentPageIndex();
                if (cur >= navCount) cur = prevPage;
                int idx = -1;
                if (k >= Keys.D1 && k <= Keys.D9) idx = (int)k - (int)Keys.D1;
                else if (k == Keys.PageDown) idx = (cur + 1) % navCount;
                else if (k == Keys.PageUp) idx = (cur + navCount - 1) % navCount;
                if (idx >= 0 && idx < navCount)
                {
                    if (txtSearch != null && txtSearch.Text.Length > 0) { searchNav = true; txtSearch.Text = ""; searchNav = false; }
                    ShowPage(idx);
                    return true;
                }
            }
            return base.ProcessCmdKey(ref msg, keyData);
        }

        // One-time hello for a new launcher.ini.
        void ShowWelcome()
        {
            try
            {
                if (Ini.Get(configPath, "Launcher", "Welcomed", "0") == "1") return;
                Ini.Set(configPath, "Launcher", "Welcomed", "1");
                MessageBox.Show(this,
                    "Welcome to Detroit DGI.\n\n" +
                    "1. On the Game page, check that the game folder is right (Browse if not).\n" +
                    "2. Click Install / update mod files.\n" +
                    "3. On the Presets page, pick Quality, Balanced, Performance or Max and click Apply preset.\n" +
                    "4. Click Launch game.\n\n" +
                    "Everything else is optional: each page has its own settings, and Ctrl+1 to Ctrl+9 jump between pages.",
                    Text, MessageBoxButtons.OK, MessageBoxIcon.Information);
            }
            catch (Exception) { }
        }

        // ---------------------------------------------------------------- presets
        void RefreshPresetList(string select)
        {
            presetNames.Clear();
            foreach (string n in PresetStore.Names(configPath))
                if (!PresetStore.IsBuiltIn(n)) presetNames.Add(n);
            int fixedCount = 1 + PresetStore.BuiltInNames.Length;
            string[] items = new string[presetNames.Count + fixedCount];
            items[0] = "Default";
            for (int i = 0; i < PresetStore.BuiltInNames.Length; i++) items[i + 1] = PresetStore.BuiltInNames[i];
            for (int i = 0; i < presetNames.Count; i++) items[i + fixedCount] = presetNames[i];
            int index = 0;
            for (int i = 0; i < items.Length; i++)
                if (i > 0 && string.Equals(items[i], select, StringComparison.OrdinalIgnoreCase)) index = i;
            cmbPreset.Setup(items, false, 0);
            cmbPreset.SelectedIndex = index;
            cmbPreset.Invalidate();
            UpdatePresetButtons();
        }

        void UpdatePresetButtons()
        {
            if (btnPresetApply == null) return;
            bool ok = IsGameFolder(txtFolder.Text);
            bool custom = cmbPreset.SelectedIndex > PresetStore.BuiltInNames.Length;
            btnPresetApply.Enabled = ok && cmbPreset.SelectedIndex >= 0;
            btnPresetSave.Enabled = ok;
            btnPresetUpdate.Enabled = ok && custom;
            btnPresetDelete.Enabled = custom;
            btnPresetExport.Enabled = ok;
            btnPresetImport.Enabled = true;
            if (btnPresetSuggested != null) btnPresetSuggested.Enabled = ok && suggestedPreset >= 0;
            if (lblPresetCurrent != null)
            {
                if (!ok) lblPresetCurrent.Text = "";
                else
                {
                    string m = MatchingPreset();
                    lblPresetCurrent.Text = m.StartsWith("none", StringComparison.Ordinal) ? "Custom values (no preset matches)" : m;
                }
            }
        }

        string SelectedPresetName()
        {
            int i = cmbPreset.SelectedIndex;
            int k = i - 1 - PresetStore.BuiltInNames.Length;
            return (k >= 0 && k < presetNames.Count) ? presetNames[k] : null;
        }

        void ApplyPreset()
        {
            if (!IsGameFolder(txtFolder.Text)) return;
            if (cmbPreset.SelectedIndex < 0) return;
            // A built-in or saved preset is written to ReShade.ini below; the running game would overwrite it
            // (launcher review Dec 5 2026).
            if (!EnsureGameClosed()) return;
            FlushPendingSave();   // Dec 10 2026 review: a waiting slider change is saved before the preset is written
            string name = SelectedPresetName();
            int sel = cmbPreset.SelectedIndex;
            bool builtIn = sel > 0 && sel <= PresetStore.BuiltInNames.Length;
            if (builtIn) name = PresetStore.BuiltInNames[sel - 1];
            if (name == null)
            {
                // Default: the same values as "Reset to defaults", except frame generation and
                // the frame limit, which are never part of a preset.
                loading = true;
                bool keepFg = chkFg.Checked;
                int keepFgMethod = cmbFgMethod.SelectedIndex;
                int keepFgMultiplier = cmbFgMultiplier.SelectedIndex;  // Dec 13 2026 review: display settings too
                int keepMfgUnlocker = cmbMfgUnlocker.SelectedIndex;
                bool keepFrameLimit = chkFrameLimit.Checked;
                decimal keepFrameLimitFps = numFrameLimit.Value;
                decimal keepFrameLimitBackground = numFrameLimitBackground.Value;
                ResetControlsToDefaults();
                chkFg.Checked = keepFg;
                SelectIndex(cmbFgMethod, keepFgMethod);
                SelectIndex(cmbFgMultiplier, keepFgMultiplier);
                SelectIndex(cmbMfgUnlocker, keepMfgUnlocker);
                chkFrameLimit.Checked = keepFrameLimit;
                numFrameLimit.Value = keepFrameLimitFps;
                numFrameLimitBackground.Value = keepFrameLimitBackground;
                loading = false;
                Relayout();
                OnSettingChanged();
                lblPresetInfo.Text = "Applied the default settings.";
                Relayout();
                return;
            }
            List<string[]> pairs = builtIn ? PresetStore.BuiltInValues(name) : PresetStore.Load(configPath, name);
            if (pairs.Count == 0)
            {
                MessageBox.Show(this, "The preset \"" + name + "\" has no settings in launcher.ini.", Text);
                return;
            }
            try
            {
                // Write the stored values, then load them through the normal path so every
                // control is set the same way as at startup.
                Ini.SetMany(ReShadeIni, Section, pairs);
            }
            catch (UnauthorizedAccessException)
            {
                ReportAccessDenied();
                return;
            }
            catch (Exception ex)
            {
                MessageBox.Show(this, "Could not apply the preset:\n" + ex.Message, Text);
                return;
            }
            LoadSettings();
            OnSettingChanged();
            lblPresetInfo.Text = "Applied \"" + name + "\"." + (builtIn && sel != PresetStore.BuiltInNames.Length ? " Below Native AA needs the exe patch (see Upscaling)." : "");
            Relayout();
        }

        // ---- preset files
        void ExportPreset()
        {
            if (!IsGameFolder(txtFolder.Text)) return;
            using (SaveFileDialog dlg = new SaveFileDialog())
            {
                dlg.Title = "Export settings";
                dlg.Filter = "Detroit DGI preset (*.dgipreset)|*.dgipreset";
                dlg.DefaultExt = "dgipreset";
                dlg.FileName = "My preset";
                if (dlg.ShowDialog(this) != DialogResult.OK) return;
                try
                {
                    StringBuilder sb = new StringBuilder();
                    sb.AppendLine("# Detroit DGI preset");
                    foreach (string[] pair in CollectSettings()) sb.AppendLine(pair[0] + "=" + pair[1]);
                    File.WriteAllText(dlg.FileName, sb.ToString(), new UTF8Encoding(false));
                    lblPresetInfo.Text = "Exported to " + Path.GetFileName(dlg.FileName) + ".";
                    Relayout();
                }
                catch (Exception ex)
                {
                    MessageBox.Show(this, "Could not export the preset:\n" + ex.Message, Text);
                }
            }
        }

        void ImportPreset()
        {
            using (OpenFileDialog dlg = new OpenFileDialog())
            {
                dlg.Title = "Import a preset";
                dlg.Filter = "Detroit DGI preset (*.dgipreset)|*.dgipreset|All files (*.*)|*.*";
                if (dlg.ShowDialog(this) != DialogResult.OK) return;
                try
                {
                    if (new FileInfo(dlg.FileName).Length > 20000)
                    {
                        MessageBox.Show(this, "That file is too large to be a preset.", Text);
                        return;
                    }
                    string name = Path.GetFileNameWithoutExtension(dlg.FileName).Trim();
                    string problem = PresetStore.Validate(name);
                    if (problem != null)
                    {
                        MessageBox.Show(this, "Rename the file first. " + problem, Text);
                        return;
                    }
                    // Only the settings a preset can hold, and only plain numbers.
                    HashSet<string> allowed = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
                    foreach (string[] pair in CollectSettings()) allowed.Add(pair[0]);
                    List<string[]> pairs = new List<string[]>();
                    int skipped = 0;
                    foreach (string raw in File.ReadAllLines(dlg.FileName))
                    {
                        string line = raw.Trim();
                        if (line.Length == 0 || line.StartsWith("#")) continue;
                        int eq = line.IndexOf('=');
                        if (eq <= 0) { skipped++; continue; }
                        string key = line.Substring(0, eq).Trim();
                        string val = line.Substring(eq + 1).Trim();
                        if (!allowed.Contains(key) || !Regex.IsMatch(val, @"^-?\d+(\.\d+)?$")) { skipped++; continue; }
                        pairs.Add(new string[] { key, val });
                    }
                    if (pairs.Count == 0)
                    {
                        MessageBox.Show(this, "That file has no settings this launcher understands.", Text);
                        return;
                    }
                    Action<string> save = delegate(string target)
                    {
                        try
                        {
                            PresetStore.Save(configPath, target, pairs);
                            RefreshPresetList(target);
                            lblPresetInfo.Text = "Imported \"" + target + "\"" + (skipped > 0 ? " (" + skipped + " line(s) ignored)." : ".");
                            Relayout();
                        }
                        catch (Exception ex2)
                        {
                            MessageBox.Show(this, "Could not import the preset:\n" + ex2.Message, Text);
                        }
                    };
                    foreach (string existing in PresetStore.Names(configPath))
                    {
                        if (!string.Equals(existing, name, StringComparison.OrdinalIgnoreCase)) continue;
                        string t = existing;
                        Ask("A preset named \"" + existing + "\" already exists. Replace it?", "Replace", delegate { save(t); });
                        return;
                    }
                    save(name);
                }
                catch (Exception ex)
                {
                    MessageBox.Show(this, "Could not import the preset:\n" + ex.Message, Text);
                }
            }
        }

        void WritePreset(string name)
        {
            try
            {
                PresetStore.Save(configPath, name, CollectSettings());
                RefreshPresetList(name);
                lblPresetInfo.Text = "Saved \"" + name + "\".";
                Relayout();
            }
            catch (Exception ex)
            {
                MessageBox.Show(this, "Could not save the preset:\n" + ex.Message, Text);
            }
        }

        void SavePresetNew()
        {
            if (!IsGameFolder(txtFolder.Text)) return;
            string name = InputDialog.Ask(this, "Save preset", "Name for the new preset:", "");
            if (name == null) return;
            name = name.Trim();
            string problem = PresetStore.Validate(name);
            if (problem != null)
            {
                MessageBox.Show(this, problem, Text);
                return;
            }
            foreach (string existing in presetNames)
            {
                if (!string.Equals(existing, name, StringComparison.OrdinalIgnoreCase)) continue;
                string target = existing;
                Ask("A preset named \"" + existing + "\" already exists. Replace it with the current settings?", "Replace",
                    delegate { WritePreset(target); });
                return;
            }
            WritePreset(name);
        }

        void UpdatePreset()
        {
            string name = SelectedPresetName();
            if (name == null || !IsGameFolder(txtFolder.Text)) return;
            Ask("Replace the preset \"" + name + "\" with the current settings?", "Replace", delegate { WritePreset(name); });
        }

        void DeletePreset()
        {
            string name = SelectedPresetName();
            if (name == null) return;
            Ask("Delete the preset \"" + name + "\"?", "Delete", delegate { DeletePresetNow(name); });
        }

        void DeletePresetNow(string name)
        {
            try
            {
                PresetStore.Remove(configPath, name);
                RefreshPresetList("");
                lblPresetInfo.Text = "Deleted \"" + name + "\".";
                Relayout();
            }
            catch (Exception ex)
            {
                MessageBox.Show(this, "Could not delete the preset:\n" + ex.Message, Text);
            }
        }

        // ---- Page footers: render-size info, notices that appear only when they apply, reset button.
        void AddWarnRow(Func<string> text)
        {
            Label lbl = new Label();
            Panel row = AddRow("", false, delegate
            {
                string t;
                try { t = text(); }
                catch (NullReferenceException) { t = ""; }   // controls not all created yet
                lbl.Text = t;
                return t.Length > 0;
            });
            row.Controls.Clear();   // the empty caption label would cover the left part of the notice
            lbl.AutoSize = false;
            lbl.Dock = DockStyle.Fill;
            lbl.TextAlign = ContentAlignment.MiddleLeft;
            lbl.BackColor = Color.Transparent;
            lbl.Tag = "warn";
            lbl.ForeColor = Theme.Warn;
            row.Controls.Add(lbl);
        }

        void AddPageFooter(string page, Action reset, params Func<string>[] notices)
        {
            AddBlock("This page", "", false);
            foreach (Func<string> n in notices) AddWarnRow(n);
            FlatButton b = AddButtonRow("Settings on this page", "Reset this page to defaults", BtnKind.Normal);
            b.Click += delegate
            {
                if (!IsGameFolder(txtFolder.Text)) return;
                Ask("Put the " + page + " settings back to their defaults?", "Reset", delegate
                {
                    loading = true;
                    reset();
                    loading = false;
                    Relayout();
                    OnSettingChanged();
                });
            };
            tips.SetToolTip(b, "Puts only the settings on this page back to their defaults.");
        }

        Label lblRenderInfo;

        void UpdateRenderInfo()
        {
            if (lblRenderInfo == null || cmbScale == null) return;
            Size o = NativeScreen.Primary();
            string up = EffectiveDlss() ? "DLSS" : "FSR";
            double[] factor = { 0, 1.0, 1.5, 1.7, 2.0, 3.0 };
            int i = cmbScale.SelectedIndex;
            string text;
            if (!chkUpscale.Checked)
                text = "Upscaling is off, so the game renders at its own resolution scale with its own anti-aliasing.";
            else if (i <= 0 || i >= factor.Length)
                text = "Game setting: the game's own Resolution Scaling decides the render size. " + up + " upscales it to " + o.Width + " x " + o.Height + ".";
            else if (i == 1)
                text = "Native AA: renders at the full " + o.Width + " x " + o.Height + " (primary monitor) and uses " + up + " as anti-aliasing only.";
            else
            {
                int rw = (int)Math.Round(o.Width / factor[i]);
                int rh = (int)Math.Round(o.Height / factor[i]);
                text = "Renders at " + rw + " x " + rh + ", upscaled by " + up + " to " + o.Width + " x " + o.Height + " (primary monitor).";
            }
            lblRenderInfo.Text = text;
        }

        void FooterUpscaling()
        {
            Block b = AddBlock("Render resolution", "", false);
            b.FixedHeight = S(98);
            lblRenderInfo = AddLabelTo(b.Card, "", "dim", 18, 48, 660, 40);
            lblRenderInfo.TextAlign = ContentAlignment.TopLeft;
            b.OnResize = delegate(int w) { lblRenderInfo.Width = w - S(36); };
            // Picking a quality level while upscaling is off turns upscaling on (the level would do nothing otherwise).
            cmbScale.SelectedIndexChanged += delegate
            {
                if (!loading && cmbScale.SelectedIndex > 0 && !chkUpscale.Checked) chkUpscale.Checked = true;
                UpdateRenderInfo();
            };
            cmbUpscaler.SelectedIndexChanged += delegate { UpdateRenderInfo(); };
            chkUpscale.CheckedChanged += delegate { UpdateRenderInfo(); Relayout(); };
            cmbFgMethod.SelectedIndexChanged += delegate { Relayout(); };
            UpdateRenderInfo();
            AddPageFooter("Upscaling", ResetUpscaleControls,
                delegate { return (!chkUpscale.Checked && cmbScale.SelectedIndex > 1) ? "Upscaling is off, so the quality preset above is not applied." : ""; },
                delegate { return (chkFg.Checked && !chkUpscale.Checked) ? "Frame generation needs DLSS / FSR upscaling on. Without it, frame generation stays off." : ""; },
                RtMemoryNotice,
                delegate
                {
                    return (FrameGenerationValue() == 1 && IsGameFolder(txtFolder.Text)
                            && !File.Exists(Path.Combine(txtFolder.Text, FrameGenerationDll)))
                        ? "Frame generation is on, but " + FrameGenerationDll + " is not in the game folder, so it stays off."
                        : "";
                },
                delegate
                {
                    if (FrameGenerationValue() != 2) return "";
                    if (!hasNvidia) return "NVIDIA DLSS frame generation needs an NVIDIA RTX 40 or 50 series GPU. None was found, so it stays off.";
                    if (!IsGameFolder(txtFolder.Text)) return "";
                    string missing = MissingNvidiaFrameGenerationDlls(txtFolder.Text);
                    return missing.Length > 0
                        ? "NVIDIA DLSS frame generation needs NVIDIA's Streamline files in the game folder (from bin\\x64 of NVIDIA's Streamline SDK: " +
                          "streamline-sdk-v2.14.16.zip at github.com/NVIDIA-RTX/Streamline/releases). Missing: " + missing + "."
                        : "";
                });
        }

        void FooterGi()
        {
            chkGi.CheckedChanged += delegate { Relayout(); };
            cmbGiNormals.SelectedIndexChanged += delegate { Relayout(); };
            cmbGiMethod.SelectedIndexChanged += delegate { Relayout(); };
            cmbGiRes.SelectedIndexChanged += delegate { Relayout(); };
            cmbScale.SelectedIndexChanged += delegate { Relayout(); };
            numGiAo.ValueChanged += delegate { Relayout(); };
            AddPageFooter("Global Illumination", ResetGiControls,
                delegate { return (chkGi.Checked && !chkUpscale.Checked) ? "Screen-space GI needs DLSS / FSR upscaling on (Upscaling page)." : ""; },
                delegate { return (chkGi.Checked && cmbGiNormals.SelectedIndex == 1 && !chkSssr.Checked) ? "Game normals needs FidelityFX SSSR on; rebuilt normals are used for now." : ""; },
                delegate { return (chkGi.Checked && chkAo.Checked && numGiAo.Value > 0) ? "Improved ambient occlusion is on, so GI ambient occlusion is ignored." : ""; },
                delegate { return (chkGi.Checked && cmbGiMethod.SelectedIndex == 2 && cmbGiRes.SelectedIndex == 1 && cmbScale.SelectedIndex >= 4) ? "CORTAO at Half resolution looks blotchy at low render scales. Try Full." : ""; },
                delegate { return (chkContact.Checked && !chkUpscale.Checked) ? "Contact shadows need DLSS / FSR upscaling on (Upscaling page)." : ""; });
            cmbContactLamps.SelectedIndexChanged += delegate { Relayout(); };
            chkContact.CheckedChanged += delegate { Relayout(); };
        }

        void FooterReflections()
        {
            chkSssr.CheckedChanged += delegate { Relayout(); };
            cmbGiNormals.SelectedIndexChanged += delegate { Relayout(); };
            AddPageFooter("Reflections", ResetSssrControls,
                delegate { return (!chkSssr.Checked && chkGi.Checked && cmbGiNormals.SelectedIndex == 1) ? "SSGI is set to use game normals, which needs this feature turned on." : ""; },
                delegate { return (chkSssr.Checked && cmbSssrDenoiser.SelectedIndex == 1 && numCompareSplit != null && numCompareSplit.Value > 0) ? "Compare split is on (Tools page), so the game's reflection filters are used instead of the FidelityFX denoiser." : ""; });
        }

        void FooterDof()
        {
            cmbDofMode.SelectedIndexChanged += delegate { Relayout(); };
            cmbMbShutter.SelectedIndexChanged += delegate { Relayout(); };
            cmbMbQuality.SelectedIndexChanged += delegate { Relayout(); };
            AddPageFooter("Depth of Field & Blur", delegate { ResetDofControls(); ResetMotionBlurControls(); },
                delegate { return (cmbDofMode.SelectedIndex > 0 && cmbScale.SelectedIndex > 1 && chkUpscale.Checked) ? "Depth of field is applied after upscaling. Check close-ups at your chosen quality preset." : ""; },
                delegate
                {
                    return ((cmbMbShutter.SelectedIndex > 0 || cmbMbQuality.SelectedIndex > 0)
                            && cmbGoMotionBlur != null && cmbGoMotionBlur.SelectedIndex == 0)
                        ? "The game's Motion blur is Off (Game graphics page), so the motion blur settings above do nothing."
                        : "";
                });
        }

        void ResetMotionBlurControls()
        {
            SelectIndex(cmbMbShutter, 0); SelectIndex(cmbMbQuality, 0); SelectIndex(cmbMbEven, 1);
        }

        void ResetLooksControls()
        {
            numLookFilm.Value = 0; numLookNatural.Value = 0; numLookNight.Value = 0; numLookHalation.Value = 0;
        }

        // Every ray-tracing setting at the add-on's own default (Ray tracing Off).
        void ResetRtControls()
        {
            chkRt.Checked = false;
            SelectIndex(cmbRtView, 2); numRtRays.Value = 2; numRtIntensity.Value = 100;
            SelectIndex(cmbRtSpecOcc, 1); numRtSpecOccRadius.Value = 1.5m;
            SelectIndex(cmbRtDenoise, 1); SelectIndex(cmbRtGhosts, 1); SelectIndex(cmbRtMemory, 1);
            SelectIndex(cmbRtUnflagged, 1); SelectIndex(cmbRtAim, 0);
            SelectIndex(cmbRtOffscreen, 1); SelectIndex(cmbRtMaterials, 1); SelectIndex(cmbRtLampViews, 0);
            SelectIndex(cmbRtWiderCulling, 0); SelectIndex(cmbRtShine, 0); SelectIndex(cmbRtSunSoft, 0); SelectIndex(cmbRtGlass, 0);
            chkRtShadows.Checked = false; numRtShadowStrength.Value = 100; SelectIndex(cmbRtShadowFilter, 1);
            chkRtAo.Checked = false; numRtAoStrength.Value = 100; numRtAoRadius.Value = 0.6m; SelectIndex(cmbRtAoHistory, 1);
            chkRtGi.Checked = false; numRtGiIntensity.Value = 100; numRtGiRays.Value = 2;
            SelectIndex(cmbRtAlbedoUse, 1);
            numRtGiFade.Value = 80; numRtGiBounceLimit.Value = 200;
            SelectIndex(cmbRtGiDenoise, 0); numRtGiFrames.Value = 64; SelectIndex(cmbRtGiSvgf, 1); SelectIndex(cmbRtGameNormals, 1);
            SelectIndex(cmbRtKey, 3);
        }

        void ResetDofControls()
        {
            SelectIndex(cmbDofMode, 1);
            SelectIndex(cmbDofQuality, 1);
            numDofFocus.Value = 100; numDofBlur.Value = 100; numDofFar.Value = 100; numDofTransition.Value = 100;
        }

        void FooterAo()
        {
            cmbAoMethod.SelectedIndexChanged += delegate { Relayout(); };
            cmbAoQuality.SelectedIndexChanged += delegate { Relayout(); };
            AddPageFooter("Ambient Occlusion", ResetAoControls,
                delegate { return (chkAo.Checked && cmbAoMethod.SelectedIndex == 1 && cmbAoQuality.SelectedIndex == 3) ? "CORTAO at Ultra costs about 4 ms more (RTX 4060, 3440x1440)." : ""; });
        }

        void ResetUpscaleControls()
        {
            SelectIndex(cmbUpscaler, hasNvidia ? 0 : 1);
            chkUpscale.Checked = true;
            SelectIndex(cmbScale, 1);
            SelectIndex(cmbFsrVersion, 0);
            SelectIndex(cmbDlssPreset, 10);
            SelectIndex(cmbJitter, 0); SelectIndex(cmbTexSharp, 0);
            numFsrBright.Value = 0; numFsrThin.Value = 0; SelectIndex(cmbWetMask, 1);
            chkUncap.Checked = false;  // Off, the same as the mod (Dec 5 2026 code review, the author)
            chkFrameLimit.Checked = false;
            numFrameLimit.Value = 60;
            numFrameLimitBackground.Value = 0;
            chkFg.Checked = false;
            SelectIndex(cmbFgMethod, 0);
            SelectIndex(cmbFgMultiplier, 0);
            SelectIndex(cmbMfgUnlocker, 0);
            numSharp.Value = 0;
        }

        void ResetGiControls()
        {
            chkGi.Checked = false;
            SelectIndex(cmbGiQuality, 3);
            SelectIndex(cmbGiRes, 0);
            SelectIndex(cmbGiMethod, 2);
            SelectIndex(cmbGiNormals, 1);
            numGiIntensity.Value = 115; numGiBounce.Value = 100; numGiFade.Value = 300; numGiBounceLimit.Value = 1000; numGiRadius.Value = 1.5m;
            numGiThickness.Value = 0.3m; numGiAo.Value = 0; numGiSmooth.Value = 95;
            SelectIndex(cmbGiDenoise, 0); SelectIndex(cmbAoDenoise, 0); SelectIndex(cmbGiDenoiser, 1);
            chkContact.Checked = false; numContactStrength.Value = 100;
            SelectIndex(cmbContactLength, 1); SelectIndex(cmbContactFilter, 1); SelectIndex(cmbContactLamps, 0); SelectIndex(cmbContactGlass, 1);
            ResetSkinControls();
        }

        void ResetSkinControls()
        {
            numSkinDetail.Value = 0; numSkinSoftness.Value = 100; numSkinShine.Value = 100;
            SelectIndex(cmbSkinQuality, 0); numSkinBleed.Value = 0;
        }

        // Beyond Ultra only raises the game's Ultra level, so each one needs its game option on Ultra.
        // Nothing is shown while the game's options are unknown (not saved yet: index -1).
        string BeyondUltraNotice()
        {
            List<string> need = new List<string>();
            if (cmbUltraShadows.SelectedIndex > 0 && cmbGoShadow.SelectedIndex >= 0 && cmbGoShadow.SelectedIndex != 3) need.Add("Shadow quality");
            if (cmbUltraModel.SelectedIndex > 0 && cmbGoModel.SelectedIndex >= 0 && cmbGoModel.SelectedIndex != 3) need.Add("Model quality");
            if (cmbUltraTexture.SelectedIndex > 0 && cmbGoTexture.SelectedIndex >= 0 && cmbGoTexture.SelectedIndex != 3) need.Add("Texture quality");
            if (cmbUltraVolumetric.SelectedIndex > 0 && cmbGoVolumetric.SelectedIndex >= 0 && cmbGoVolumetric.SelectedIndex != 3) need.Add("Volumetric lighting");
            if (need.Count == 0) return "";
            return "Beyond Ultra needs Ultra: set " + string.Join(", ", need.ToArray()) + " to Ultra above.";
        }

        void ResetBeyondUltraControls()
        {
            SelectIndex(cmbUltraShadows, 0); SelectIndex(cmbUltraModel, 0);
            SelectIndex(cmbUltraTexture, 0); SelectIndex(cmbUltraVolumetric, 0);
        }

        void ResetSssrControls()
        {
            chkSssr.Checked = false;
            numSssrRays.Value = 2; numSssrIntensity.Value = 100; numSssrThickness.Value = 4; numSssrSteps.Value = 128;
            // Shortcuts, stability and cache filtering match the mod's defaults since the Dec 5 2026 menu cleanup
            // (launcher review Dec 5: Reset still put back the older 0 / 70 / Smooth).
            SelectIndex(cmbSssrShortcuts, 1);
            SelectIndex(cmbSssrEarlyExit, 0);
            SelectIndex(cmbSssrUnflagged, 1); SelectIndex(cmbSssrUnflaggedRays, 0); SelectIndex(cmbSssrCache, 0); SelectIndex(cmbSssrCacheUnflagged, 1);
            SelectIndex(cmbSssrDenoiser, 1); numSssrDenoiseStability.Value = 100; numSssrDenoiseSharpness.Value = 100;
            SelectIndex(cmbSssrCacheQuality, 1); numSssrCacheStrength.Value = 100; SelectIndex(cmbSssrCacheSharp, 1);
            SelectIndex(cmbSssrCacheLookups, 1);
            SelectIndex(cmbSssrCacheLayers, 0); SelectIndex(cmbSssrCacheLifetime, 0); numSssrCacheAge.Value = 300;
            ResetCubemapControls();
        }

        void ResetCubemapControls()
        {
            SelectIndex(cmbCubeOcclusion, 0); numCubeOccStrength.Value = 100; numCubeOccRadius.Value = 1;
            SelectIndex(cmbCubeHardening, 0); numCubeHardStrength.Value = 100;
        }

        void ResetAoControls()
        {
            chkAo.Checked = false;
            SelectIndex(cmbAoMethod, 0);
            SelectIndex(cmbAoQuality, 2);
            numAoRadius.Value = 0.6m; numAoStrength.Value = 100;
            SelectIndex(cmbAoDenoise, 0); SelectIndex(cmbGiDenoise, 0);
            // Temporal filter and Skip the game's AO are On in the mod since the Dec 5 2026 menu cleanup.
            SelectIndex(cmbAoTemporal, 1); SelectIndex(cmbAoSkip, 1); SelectIndex(cmbAoBounce, 0);
        }

        // ---- desktop shortcut
        void AddDesktopShortcut()
        {
            try
            {
                string exe = Application.ExecutablePath;
                string dir = Path.GetDirectoryName(exe);
                string ico = Path.Combine(dir, "DGI.ico");
                using (Bitmap bmp = new Bitmap(256, 256, System.Drawing.Imaging.PixelFormat.Format32bppArgb))
                {
                    using (Graphics g = Graphics.FromImage(bmp))
                    {
                        g.Clear(Color.Transparent);
                        Logo.Draw(g, new Rectangle(0, 0, 256, 256));
                    }
                    using (MemoryStream png = new MemoryStream())
                    {
                        bmp.Save(png, System.Drawing.Imaging.ImageFormat.Png);
                        byte[] data = png.ToArray();
                        using (FileStream fs = new FileStream(ico, FileMode.Create, FileAccess.Write))
                        using (BinaryWriter w = new BinaryWriter(fs))
                        {
                            w.Write((short)0); w.Write((short)1); w.Write((short)1);
                            w.Write((byte)0); w.Write((byte)0); w.Write((byte)0); w.Write((byte)0);
                            w.Write((short)1); w.Write((short)32);
                            w.Write(data.Length); w.Write(22);
                            w.Write(data);
                        }
                    }
                }
                string link = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.DesktopDirectory), "Detroit DGI Launcher.lnk");
                Type t = Type.GetTypeFromProgID("WScript.Shell");
                object sh = Activator.CreateInstance(t);
                object sc = t.InvokeMember("CreateShortcut", System.Reflection.BindingFlags.InvokeMethod, null, sh, new object[] { link });
                Type st = sc.GetType();
                st.InvokeMember("TargetPath", System.Reflection.BindingFlags.SetProperty, null, sc, new object[] { exe });
                st.InvokeMember("WorkingDirectory", System.Reflection.BindingFlags.SetProperty, null, sc, new object[] { dir });
                st.InvokeMember("IconLocation", System.Reflection.BindingFlags.SetProperty, null, sc, new object[] { ico + ",0" });
                st.InvokeMember("Description", System.Reflection.BindingFlags.SetProperty, null, sc, new object[] { "Detroit DGI Launcher" });
                st.InvokeMember("Save", System.Reflection.BindingFlags.InvokeMethod, null, sc, null);
                btnShortcut.Text = "Shortcut added \u2713";
                System.Windows.Forms.Timer rt = new System.Windows.Forms.Timer();
                rt.Interval = 2500;
                rt.Tick += delegate { rt.Stop(); rt.Dispose(); btnShortcut.Text = "Add desktop shortcut"; };
                rt.Start();
            }
            catch (Exception ex)
            {
                MessageBox.Show(this, "Could not create the shortcut:\n" + ex.Message, Text);
            }
        }

        // ---- inline question (replaces pop-up Yes/No dialogs)
        void Ask(string text, string yes, Action onYes)
        {
            confirmAction = onYes;
            confirmHost.Visible = true;
            confirmBar.Ask(text, yes);
        }

        // ---- defaults, modified markers and per-setting reset
        void CaptureDefaults()
        {
            bool was = loading;
            loading = true;
            ResetControlsToDefaults();
            ResetDisplayControls();
            foreach (Row r in rows)
            {
                if (r.Input == null || r.Block == null || r.Block.Page == null) continue;
                if (Array.IndexOf(TrackedPages, r.Block.Page.Name) < 0) continue;
                Choice c = r.Input as Choice;
                NumBox n = r.Input as NumBox;
                CheckBox k = r.Input as CheckBox;
                if (c != null) r.Default = c.SelectedIndex;
                else if (n != null) r.Default = n.Value;
                else if (k != null) r.Default = k.Checked;
                else continue;
                AttachReset(r);
            }
            foreach (Page pg in pages)
            {
                if (Array.IndexOf(TrackedPages, pg.Name) < 0) continue;
                foreach (Block b in pg.Blocks)
                {
                    if (b.Switch == null) continue;
                    b.SwitchDefault = b.Switch.Checked;
                    b.HasSwitchDefault = true;
                }
            }
            loading = was;
            defaultsReady = true;
        }

        void AttachReset(Row r)
        {
            Label m = new Label();
            m.Text = "↺";
            m.Tag = "accent";
            m.AutoSize = false;
            m.Font = new Font("Segoe UI Symbol", 11f * textScale);
            m.TextAlign = ContentAlignment.MiddleCenter;
            m.Cursor = Cursors.Hand;
            m.BackColor = Color.Transparent;
            m.ForeColor = Theme.AccentLight;
            m.SetBounds(r.Input.Right + S(8), S(3), S(28), S(28));
            m.Visible = false;
            Row rr = r;
            m.Click += delegate { ResetRow(rr); };
            r.Panel.Controls.Add(m);
            r.ResetMark = m;
            tips.SetToolTip(m, "Reset this setting to its default");
        }

        static bool IsModified(Row r)
        {
            if (r.Default == null) return false;
            Choice c = r.Input as Choice;
            NumBox n = r.Input as NumBox;
            CheckBox k = r.Input as CheckBox;
            if (c != null) return c.SelectedIndex != (int)r.Default;
            if (n != null) return n.Value != (decimal)r.Default;
            if (k != null) return k.Checked != (bool)r.Default;
            return false;
        }

        void ResetRow(Row r)
        {
            if (r.Default == null) return;
            Choice c = r.Input as Choice;
            NumBox n = r.Input as NumBox;
            CheckBox k = r.Input as CheckBox;
            if (c != null) c.SelectedIndex = (int)r.Default;
            else if (n != null) n.Value = (decimal)r.Default;
            else if (k != null) k.Checked = (bool)r.Default;
        }

        void UpdateModified()
        {
            if (!defaultsReady) return;
            bool[] mod = new bool[pages.Count];
            foreach (Row r in rows)
            {
                if (r.Default == null) continue;
                bool m = IsModified(r);
                if (r.ResetMark != null && r.ResetMark.Visible != m) r.ResetMark.Visible = m;
                if (m)
                {
                    int pi = pages.IndexOf(r.Block.Page);
                    if (pi >= 0) mod[pi] = true;
                }
            }
            for (int i = 0; i < pages.Count; i++)
            {
                foreach (Block b in pages[i].Blocks)
                    if (b.HasSwitchDefault && b.Switch.Checked != b.SwitchDefault) mod[i] = true;
                if (pages[i].Nav.Dot != mod[i])
                {
                    pages[i].Nav.Dot = mod[i];
                    pages[i].Nav.Invalidate();
                }
            }
            UpdateSummary();
        }

        // ---- the "Current setup" card on the Game page
        void UpdateSummary()
        {
            if (lblSummary == null || chkUpscale == null || cmbAspect == null) return;
            string[] scales = { "game scale", "Native AA", "67%", "59%", "50%", "33%" };
            string[] giQ = { "Low", "Medium", "High", "Ultra" };
            string[] aoM = { "XeGTAO", "CORTAO", "GT-VBAO" };
            string[] outM = { "Output Auto", "SDR", "HDR10" };
            string[] toneM = { "Vanilla tone mapper", "RenoDRT", "PsychoV-17", "PsychoV-22", "PsychoV-24" };
            string name = MatchingPreset();
            name = name.StartsWith("none", StringComparison.Ordinal) ? "Custom" : name.Replace(" (built in)", "");
            List<string> a = new List<string>();
            a.Add(name);
            a.Add(chkUpscale.Checked
                ? (EffectiveDlss() ? "DLSS " : "FSR ") + scales[Math.Min(Math.Max(cmbScale.SelectedIndex, 0), scales.Length - 1)]
                : "Upscaling off");
            a.Add(chkGi.Checked ? "GI " + giQ[Math.Min(Math.Max(cmbGiQuality.SelectedIndex, 0), 3)] : "GI off");
            a.Add(chkSssr.Checked ? (cmbSssrDenoiser != null && cmbSssrDenoiser.SelectedIndex == 1 ? "Reflections on (FidelityFX denoiser)" : "Reflections on") : "Reflections off");
            a.Add(chkAo.Checked ? aoM[Math.Min(Math.Max(cmbAoMethod.SelectedIndex, 0), 2)] + " AO" : "AO off");
            if (chkContact != null && chkContact.Checked) a.Add("Contact shadows");
            if (numSkinDetail != null && (numSkinDetail.Value != 0 || numSkinSoftness.Value != 100 || numSkinShine.Value != 100
                || cmbSkinQuality.SelectedIndex != 0 || numSkinBleed.Value != 0)) a.Add("Skin adjusted");
            if (cmbUltraShadows != null && (cmbUltraShadows.SelectedIndex > 0 || cmbUltraModel.SelectedIndex > 0
                || cmbUltraTexture.SelectedIndex > 0 || cmbUltraVolumetric.SelectedIndex > 0)) a.Add("Beyond Ultra");
            if (chkUncap.Checked) a.Add("FPS uncapped");
            if (chkFrameLimit != null && chkFrameLimit.Checked) a.Add("Frame limit " + ((int)numFrameLimit.Value).ToString() + " fps");
            if (numFrameLimitBackground != null && numFrameLimitBackground.Value > 0) a.Add("Alt-tab cap " + ((int)numFrameLimitBackground.Value).ToString() + " fps");
            if (chkFg != null && chkFg.Checked) a.Add(FrameGenerationValue() == 2 ? "Frame generation (NVIDIA DLSS)" : "Frame generation (AMD FSR)");
            if (chkRt != null && chkRt.Checked) a.Add("Ray tracing (experimental)");
            List<string> b = new List<string>();
            b.Add(outM[Math.Min(Math.Max(cmbOutputMode.SelectedIndex, 0), 2)]);
            b.Add(toneM[Math.Min(Math.Max(cmbToneMap.SelectedIndex, 0), 4)]);
            b.Add(cmbAspect.SelectedIndex == 1 ? "Ultrawide auto" : "Ultrawide off");
            lblSummary.Text = string.Join("  ·  ", a.ToArray()) + "\r\n" + string.Join("  ·  ", b.ToArray());
        }

        // ---- search
        void SearchChanged()
        {
            if (searchNav || searchIndex < 0) return;
            string q = txtSearch.Text.Trim();
            if (q.Length == 0)
            {
                if (CurrentPageIndex() == searchIndex) ShowPage(prevPage);
                return;
            }
            if (CurrentPageIndex() != searchIndex)
            {
                prevPage = CurrentPageIndex();
                ShowPage(searchIndex);
                txtSearch.Focus();
                txtSearch.SelectionStart = txtSearch.Text.Length;
            }
            BuildResults(q);
        }

        static bool HasAllWords(string hay, string[] words)
        {
            foreach (string w in words)
                if (hay.IndexOf(w, StringComparison.Ordinal) < 0) return false;
            return true;
        }

        void BuildResults(string q)
        {
            string[] words = q.ToLowerInvariant().Split(new char[] { ' ' }, StringSplitOptions.RemoveEmptyEntries);
            List<SearchItem> first = new List<SearchItem>();    // the name matches
            List<SearchItem> second = new List<SearchItem>();   // only the description matches
            for (int pi = 0; pi < searchIndex; pi++)
            {
                Page pg = pages[pi];
                foreach (Block b in pg.Blocks)
                {
                    if (b.Visible != null && !b.Visible()) continue;   // a card that is hidden now (ray tracing off)
                    if (b.Switch != null)
                        AddHit(first, second, words, pg.Name, b.Switch.Text, tips.GetToolTip(b.Switch), b);
                    foreach (Row r in rows)
                    {
                        if (r.Block != b || r.Input == null || r.Caption == null || r.Caption.Text.Length == 0) continue;
                        if (r.Caption.Text == "Cache layers") continue;   // hidden: the mod always uses one layer
                        AddHit(first, second, words, pg.Name, r.Caption.Text, r.Tip, r);
                    }
                }
            }
            first.AddRange(second);
            if (first.Count > 40) first.RemoveRange(40, first.Count - 40);
            resultList.Items = first;
            lblNoResults.Visible = first.Count == 0;
            secResults.FixedHeight = Math.Max(S(90), S(56) + first.Count * resultList.RowHeight);
            Relayout();
            resultList.Invalidate();
        }

        void AddHit(List<SearchItem> first, List<SearchItem> second, string[] words, string page, string label, string tip, object target)
        {
            string name = (label + " " + page).ToLowerInvariant();
            string all = (label + " " + page + " " + tip).ToLowerInvariant();
            if (!HasAllWords(all, words)) return;
            string t = (tip ?? "").Replace("\r", " ").Replace("\n", " ");
            if (t.Length > 150) t = t.Substring(0, 147) + "...";
            SearchItem it = new SearchItem();
            it.Page = page; it.Label = label; it.Tip = t; it.Target = target;
            if (HasAllWords(name, words)) first.Add(it); else second.Add(it);
        }

        void GoToResult(SearchItem it)
        {
            Row row = it.Target as Row;
            Block blk = it.Target as Block;
            Block b = row != null ? row.Block : blk;
            if (b == null) return;
            int pi = pages.IndexOf(b.Page);
            searchNav = true;
            txtSearch.Text = "";
            searchNav = false;
            if (pi < 0) return;
            ShowPage(pi);
            if (row != null && row.Advanced && !b.ShowAdvanced) b.ShowAdvanced = true;
            Relayout();
            try
            {
                Control target = row != null ? (Control)row.Panel : b.Card;
                ScrollPage sp = pages[pi].Panel;
                Point pt = sp.PointToClient(target.PointToScreen(Point.Empty));
                int y = -sp.AutoScrollPosition.Y + pt.Y - S(90);
                sp.AutoScrollPosition = new Point(0, Math.Max(0, y));
                Relayout();
            }
            catch (Exception) { }
            if (row != null && row.Caption != null) Pulse(row.Caption);
        }

        // Highlights a row's name for a moment after a search result leads to it.
        void Pulse(Label l)
        {
            if (pulseTimer == null)
            {
                pulseTimer = new System.Windows.Forms.Timer();
                pulseTimer.Interval = 1800;
                pulseTimer.Tick += delegate
                {
                    pulseTimer.Stop();
                    if (pulseLabel == null) return;
                    pulseLabel.ForeColor = Theme.RoleColor((string)pulseLabel.Tag);
                    pulseLabel.Font = Font;
                    pulseLabel = null;
                };
            }
            if (pulseLabel != null)
            {
                pulseLabel.ForeColor = Theme.RoleColor((string)pulseLabel.Tag);
                pulseLabel.Font = Font;
            }
            pulseTimer.Stop();
            pulseLabel = l;
            l.ForeColor = Theme.AccentLight;
            l.Font = fontBold;
            pulseTimer.Start();
        }

        // ---- Status chips on the Game page
        void LayoutChips()
        {
            if (chipExe == null) return;
            int x = S(18), y = S(96);
            foreach (StatusChip c in new StatusChip[] { chipExe, chipMod, chipReShade, chipGpu })
            {
                if (!c.Visible) continue;
                int cw = c.FitWidth();
                if (x + cw > gameCardWidth - S(18) && x > S(18)) { x = S(18); y += S(34); }
                c.SetBounds(x, y, cw, S(28));
                x += cw + S(8);
            }
            int below = y + S(28) + S(10);
            lblHint.Visible = lblHint.Text.Length > 0;
            lblHint.SetBounds(S(18), below, Math.Max(S(100), gameCardWidth - S(36)), S(22));
            lblSession.Top = lblHint.Visible ? below + S(26) : below;
        }

        void UpdateChips()
        {
            if (chipExe == null) return;
            if (!IsGameFolder(txtFolder.Text))
            {
                chipExe.Set("Game not found", 3);
                chipMod.Visible = chipReShade.Visible = chipGpu.Visible = false;
                lblHint.Text = "";
                LayoutChips();
                return;
            }
            chipMod.Visible = chipReShade.Visible = chipGpu.Visible = true;
            ExeState st = GetExeState();
            int hintFrom = -1;
            switch (st)
            {
                case ExeState.Patched: chipExe.Set("Exe patched", 1); break;
                case ExeState.Original: chipExe.Set("Exe original", 0); break;
                case ExeState.Unsupported: chipExe.Set("Exe unsupported", 2); break;
                default: chipExe.Set("Exe missing", 3); break;
            }
            string m = lblMod.Text;
            if (m.IndexOf("turned off", StringComparison.Ordinal) >= 0) chipMod.Set("Mod off", 2);
            else if (m.IndexOf("missing", StringComparison.Ordinal) >= 0) chipMod.Set("Mod files missing", 3);
            else if (m.IndexOf("update available", StringComparison.Ordinal) >= 0) chipMod.Set("Mod update available", 2);
            else chipMod.Set("Mod up to date", 1);
            if (lblReShade.Text.StartsWith("ReShade: found", StringComparison.Ordinal)) chipReShade.Set("ReShade found", 1);
            else chipReShade.Set("ReShade not found", 3);
            if (!hasNvidia) chipGpu.Set("FSR (no NVIDIA GPU)", 0);
            else if (File.Exists(Path.Combine(txtFolder.Text, "nvngx_dlss.dll"))) chipGpu.Set("DLSS ready", 1);
            else chipGpu.Set("DLSS dll missing", 2);

            StatusChip[] chips = { chipExe, chipMod, chipReShade, chipGpu };
            Label[] details = { lblExe, lblMod, lblReShade, lblDlss };
            string hint = "";
            for (int i = 0; i < chips.Length; i++)
            {
                tips.SetToolTip(chips[i], details[i].Text);
                if (hintFrom < 0 && chips[i].Tone >= 2) { hintFrom = i; hint = details[i].Text; }
            }
            lblHint.Text = hint;
            lblHint.ForeColor = (hintFrom >= 0 && chips[hintFrom].Tone == 3) ? Theme.Bad : Theme.Warn;
            LayoutChips();
        }

        // ---- "Saved" feedback in the sidebar
        void ShowSaved()
        {
            if (lblSaved == null) return;
            bool running = GameRunning();
            lblSaved.Text = running ? "Saved - applies next launch" : "✓ Saved";
            lblSaved.Tag = running ? "warn" : "good";
            lblSaved.ForeColor = Theme.RoleColor(running ? "warn" : "good");
            lblSaved.Visible = true;
            saveTimer.Stop();
            saveTimer.Start();
        }

        // ---- Extra lines for "Copy diagnostics"
        static bool SameValue(string a, string b)
        {
            if (string.Equals(a, b, StringComparison.Ordinal)) return true;
            float x, y;
            return float.TryParse(a, System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out x)
                && float.TryParse(b, System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out y)
                && x == y;
        }

        static bool MatchesLive(Dictionary<string, string> cur, List<string[]> pairs)
        {
            if (pairs.Count == 0) return false;
            foreach (string[] pair in pairs)
            {
                string v;
                if (!cur.TryGetValue(pair[0], out v) || !SameValue(v, pair[1])) return false;
            }
            return true;
        }

        // Which preset the controls currently match (built in first, then yours).
        string MatchingPreset()
        {
            Dictionary<string, string> cur = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
            foreach (string[] pair in CollectSettings()) cur[pair[0]] = pair[1];
            foreach (string n in PresetStore.BuiltInNames)
                if (MatchesLive(cur, PresetStore.BuiltInValues(n))) return n + " (built in)";
            foreach (string n in PresetStore.Names(configPath))
                if (!PresetStore.IsBuiltIn(n) && MatchesLive(cur, PresetStore.Load(configPath, n))) return n;
            return "none (custom values)";
        }

        void AppendDiagnosticExtras(StringBuilder sb)
        {
            try
            {
                Size o = NativeScreen.Primary();
                sb.AppendLine("Primary monitor: " + o.Width + "x" + o.Height + " (physical pixels), " + Screen.AllScreens.Length + " monitor(s)");
                sb.AppendLine("Upscaler in use: " + (EffectiveDlss() ? "DLSS" : "FSR") + " (choice: " + cmbUpscaler.SelectedIndex + ")");
                if (lblRenderInfo != null) sb.AppendLine("Render size: " + lblRenderInfo.Text);
                sb.AppendLine("Matching preset: " + MatchingPreset());
                sb.AppendLine("Game running: " + (GameRunning() ? "yes" : "no"));
                sb.AppendLine("Large text: " + (largeText ? "on" : "off") + ", UI scale " + uiScale.ToString("0.00", System.Globalization.CultureInfo.InvariantCulture));
            }
            catch (Exception ex)
            {
                sb.AppendLine("(extra diagnostics failed: " + ex.Message + ")");
            }
        }

        // HDR and Ultrawide: display settings. Not part of any preset.
        List<string[]> CollectDisplay()
        {
            List<string[]> v = new List<string[]>();
            v.Add(new string[] { "OutputMode", cmbOutputMode.SelectedIndex.ToString() });
            v.Add(new string[] { "ToneMapTypeV2", cmbToneMap.SelectedIndex.ToString() });
            v.Add(new string[] { "PeakBrightnessSource", cmbPeakSource.SelectedIndex.ToString() });
            v.Add(new string[] { "ToneMapPeakNits", NumText(numPeakNits) });
            v.Add(new string[] { "ToneMapGameNits", NumText(numGameNits) });
            v.Add(new string[] { "ToneMapUINits", NumText(numUiNits) });
            v.Add(new string[] { "ColorGradeExposure", NumText(numExposure) });
            v.Add(new string[] { "ColorGradeHighlights", NumText(numHighlights) });
            v.Add(new string[] { "ColorGradeShadows", NumText(numShadows) });
            v.Add(new string[] { "ColorGradeContrast", NumText(numContrast) });
            v.Add(new string[] { "ColorGradeSaturation", NumText(numSaturation) });
            v.Add(new string[] { "SceneGradeStrength", NumText(numSceneGrade) });
            v.Add(new string[] { "ColorGradeHighlightSaturation", NumText(numHighSat) });
            v.Add(new string[] { "ColorGradeBlowout", NumText(numBlowout) });
            v.Add(new string[] { "ColorGradeFlare", NumText(numFlare) });
            v.Add(new string[] { "ColorGradeConeResponse", NumText(numCone) });
            v.Add(new string[] { "ToneMapPsychoVExposureMatch", chkExpMatch.Checked ? "1" : "0" });
            v.Add(new string[] { "ToneMapPsychoVVanillaHDRSlope", NumText(numSlope) });
            v.Add(new string[] { "CASMode", cmbCas.SelectedIndex.ToString() });
            v.Add(new string[] { "CASStrength", NumText(numCasStrength) });
            v.Add(new string[] { "FilmGrain", NumText(numFilmGrain) });
            v.Add(new string[] { "BloomStrength", NumText(numBloomStrength) });
            v.Add(new string[] { "BloomThreshold", NumText(numBloomThreshold) });
            v.Add(new string[] { "BloomSize", NumText(numBloomSize) });
            v.Add(new string[] { "AspectRatioMode", cmbAspect.SelectedIndex.ToString() });
            // Compare tools: saved with the display settings, never part of a preset.
            v.Add(new string[] { "SSSRSplit", NumText(numCompareSplit) });
            v.Add(new string[] { "CompareShotKey", cmbCompareKey.SelectedIndex.ToString() });
            // Frame generation (Upscaling page): experimental, so never part of a preset.
            v.Add(new string[] { "FrameGeneration", FrameGenerationValue().ToString() });
            v.Add(new string[] { "FrameGenerationMultiplier", cmbFgMultiplier.SelectedIndex.ToString() });
            v.Add(new string[] { "MfgUnlocker", cmbMfgUnlocker.SelectedIndex.ToString() });
            // Frame limit (Upscaling page): depends on the display, so never part of a preset.
            v.Add(new string[] { "FrameLimit", chkFrameLimit.Checked ? "1" : "0" });
            v.Add(new string[] { "FrameLimitFps", NumText(numFrameLimit) });
            v.Add(new string[] { "FrameLimitBackground", NumText(numFrameLimitBackground) });
            // Beyond Ultra (Game graphics page): raises the game's own Ultra level, never part of a preset.
            v.Add(new string[] { "UltraShadows", cmbUltraShadows.SelectedIndex.ToString() });
            v.Add(new string[] { "UltraModelDetail", cmbUltraModel.SelectedIndex.ToString() });
            v.Add(new string[] { "UltraTextureMemory", cmbUltraTexture.SelectedIndex.ToString() });
            v.Add(new string[] { "UltraVolumetrics", cmbUltraVolumetric.SelectedIndex.ToString() });
            // Looks (HDR page, core add-on).
            v.Add(new string[] { "LookFilmPrint", NumText(numLookFilm) });
            v.Add(new string[] { "LookNatural", NumText(numLookNatural) });
            v.Add(new string[] { "LookNightVision", NumText(numLookNight) });
            v.Add(new string[] { "LookHalation", NumText(numLookHalation) });
            // Motion blur (Depth of Field & Blur page).
            v.Add(new string[] { "MotionBlurShutter", cmbMbShutter.SelectedIndex.ToString() });
            v.Add(new string[] { "MotionBlurQuality", cmbMbQuality.SelectedIndex.ToString() });
            v.Add(new string[] { "EvenMotionBlur", cmbMbEven.SelectedIndex.ToString() });
            // Mod / Vanilla key (Tools page).
            v.Add(new string[] { "ModToggleKey", cmbModKey.SelectedIndex.ToString() });
            // Ray tracing (Ray Tracing page): experimental, its own settings, never part of a preset.
            // The normal add-on ignores these keys; the ray-tracing one reads them.
            v.Add(new string[] { "RayTracing", chkRt.Checked ? "1" : "0" });
            v.Add(new string[] { "RtPocView", cmbRtView.SelectedIndex.ToString() });
            v.Add(new string[] { "RtPocRays", NumText(numRtRays) });
            v.Add(new string[] { "RtPocIntensity", NumText(numRtIntensity) });
            v.Add(new string[] { "RtPocSpecOcc", cmbRtSpecOcc.SelectedIndex.ToString() });
            v.Add(new string[] { "RtPocSpecOccRadius", NumText(numRtSpecOccRadius) });
            v.Add(new string[] { "RtPocDenoise", cmbRtDenoise.SelectedIndex.ToString() });
            v.Add(new string[] { "RtPocGhosts", cmbRtGhosts.SelectedIndex.ToString() });
            v.Add(new string[] { "RtPocMemory", cmbRtMemory.SelectedIndex.ToString() });
            v.Add(new string[] { "RtPocUnflagged", cmbRtUnflagged.SelectedIndex.ToString() });
            v.Add(new string[] { "RtPocAim", cmbRtAim.SelectedIndex.ToString() });
            v.Add(new string[] { "RtPocShadowMap", cmbRtOffscreen.SelectedIndex.ToString() });
            v.Add(new string[] { "RtPocMaterialsLive", cmbRtMaterials.SelectedIndex.ToString() });
            v.Add(new string[] { "RtPocLampViews", cmbRtLampViews.SelectedIndex.ToString() });
            v.Add(new string[] { "RtPocWiderCulling", cmbRtWiderCulling.SelectedIndex.ToString() });
            v.Add(new string[] { "RtPocShine", cmbRtShine.SelectedIndex.ToString() });
            v.Add(new string[] { "RtPocSunSoft", cmbRtSunSoft.SelectedIndex.ToString() });
            v.Add(new string[] { "RtPocGlass", cmbRtGlass.SelectedIndex.ToString() });
            v.Add(new string[] { "RtPocShadows", chkRtShadows.Checked ? "1" : "0" });
            v.Add(new string[] { "RtPocShadowStrength", NumText(numRtShadowStrength) });
            v.Add(new string[] { "RtPocShadowFilter", cmbRtShadowFilter.SelectedIndex.ToString() });
            v.Add(new string[] { "RtPocAo", chkRtAo.Checked ? "1" : "0" });
            v.Add(new string[] { "RtPocAoStrength", NumText(numRtAoStrength) });
            v.Add(new string[] { "RtPocAoRadius", NumText(numRtAoRadius) });
            v.Add(new string[] { "RtPocAoHistory", cmbRtAoHistory.SelectedIndex.ToString() });
            v.Add(new string[] { "RtPocGi", chkRtGi.Checked ? "1" : "0" });
            v.Add(new string[] { "RtPocGiIntensity", NumText(numRtGiIntensity) });
            v.Add(new string[] { "RtPocGiRays", NumText(numRtGiRays) });
            v.Add(new string[] { "RtPocAlbedoUse", cmbRtAlbedoUse.SelectedIndex.ToString() });
            v.Add(new string[] { "RtPocGiFade", NumText(numRtGiFade) });
            v.Add(new string[] { "RtPocGiBounceLimit", NumText(numRtGiBounceLimit) });
            v.Add(new string[] { "RtPocGiDenoise", cmbRtGiDenoise.SelectedIndex.ToString() });
            v.Add(new string[] { "RtPocGiFrames", NumText(numRtGiFrames) });
            v.Add(new string[] { "RtPocGiSvgf", cmbRtGiSvgf.SelectedIndex.ToString() });
            v.Add(new string[] { "RtPocGameNormals", cmbRtGameNormals.SelectedIndex.ToString() });
            v.Add(new string[] { "RtToggleKey", cmbRtKey.SelectedIndex.ToString() });
            return v;
        }

        void LoadDisplay()
        {
            string ini = ReShadeIni;
            SelectIndex(cmbOutputMode, ToInt(Ini.Get(ini, Section, "OutputMode", "0"), 0));
            SelectIndex(cmbToneMap, ToInt(Ini.Get(ini, Section, "ToneMapTypeV2", "1"), 1));
            SelectIndex(cmbPeakSource, ToInt(Ini.Get(ini, Section, "PeakBrightnessSource", "0"), 0));
            SetNum(numPeakNits, Ini.Get(ini, Section, "ToneMapPeakNits", "1000"), 1000m);
            SetNum(numGameNits, Ini.Get(ini, Section, "ToneMapGameNits", "203"), 203m);
            SetNum(numUiNits, Ini.Get(ini, Section, "ToneMapUINits", "203"), 203m);
            SetNum(numExposure, Ini.Get(ini, Section, "ColorGradeExposure", "1"), 1m);
            SetNum(numHighlights, Ini.Get(ini, Section, "ColorGradeHighlights", "50"), 50m);
            SetNum(numShadows, Ini.Get(ini, Section, "ColorGradeShadows", "50"), 50m);
            SetNum(numContrast, Ini.Get(ini, Section, "ColorGradeContrast", "50"), 50m);
            SetNum(numSaturation, Ini.Get(ini, Section, "ColorGradeSaturation", "50"), 50m);
            SetNum(numSceneGrade, Ini.Get(ini, Section, "SceneGradeStrength", "100"), 100m);
            SetNum(numHighSat, Ini.Get(ini, Section, "ColorGradeHighlightSaturation", "50"), 50m);
            SetNum(numBlowout, Ini.Get(ini, Section, "ColorGradeBlowout", "0"), 0m);
            SetNum(numFlare, Ini.Get(ini, Section, "ColorGradeFlare", "0"), 0m);
            SetNum(numCone, Ini.Get(ini, Section, "ColorGradeConeResponse", "50"), 50m);
            chkExpMatch.Checked = ToInt(Ini.Get(ini, Section, "ToneMapPsychoVExposureMatch", "1"), 1) != 0;
            SetNum(numSlope, Ini.Get(ini, Section, "ToneMapPsychoVVanillaHDRSlope", "100"), 100m);
            SelectIndex(cmbCas, ToInt(Ini.Get(ini, Section, "CASMode", "2"), 2));
            SetNum(numCasStrength, Ini.Get(ini, Section, "CASStrength", "100"), 100m);
            SetNum(numFilmGrain, Ini.Get(ini, Section, "FilmGrain", "100"), 100m);
            SetNum(numBloomStrength, Ini.Get(ini, Section, "BloomStrength", "100"), 100m);
            SetNum(numBloomThreshold, Ini.Get(ini, Section, "BloomThreshold", "100"), 100m);
            SetNum(numBloomSize, Ini.Get(ini, Section, "BloomSize", "100"), 100m);
            SelectIndex(cmbAspect, ToInt(Ini.Get(ini, Section, "AspectRatioMode", "1"), 1));
            SetNum(numCompareSplit, Ini.Get(ini, Section, "SSSRSplit", "0"), 0m);
            SelectIndex(cmbCompareKey, ToInt(Ini.Get(ini, Section, "CompareShotKey", "1"), 1));
            int fg = ToInt(Ini.Get(ini, Section, "FrameGeneration", "0"), 0);
            chkFg.Checked = fg != 0;
            SelectIndex(cmbFgMethod, fg == 2 ? 1 : 0);
            SelectIndex(cmbFgMultiplier, Math.Max(0, Math.Min(4, ToInt(Ini.Get(ini, Section, "FrameGenerationMultiplier", "0"), 0))));
            SelectIndex(cmbMfgUnlocker, ToInt(Ini.Get(ini, Section, "MfgUnlocker", "0"), 0) != 0 ? 1 : 0);
            chkFrameLimit.Checked = ToInt(Ini.Get(ini, Section, "FrameLimit", "0"), 0) != 0;
            SetNum(numFrameLimit, Ini.Get(ini, Section, "FrameLimitFps", "60"), 60m);
            SetNum(numFrameLimitBackground, Ini.Get(ini, Section, "FrameLimitBackground", "0"), 0m);
            SelectIndex(cmbUltraShadows, ToInt(Ini.Get(ini, Section, "UltraShadows", "0"), 0));
            SelectIndex(cmbUltraModel, ToInt(Ini.Get(ini, Section, "UltraModelDetail", "0"), 0));
            SelectIndex(cmbUltraTexture, ToInt(Ini.Get(ini, Section, "UltraTextureMemory", "0"), 0));
            SelectIndex(cmbUltraVolumetric, ToInt(Ini.Get(ini, Section, "UltraVolumetrics", "0"), 0));
            SetNum(numLookFilm, Ini.Get(ini, Section, "LookFilmPrint", "0"), 0m);
            SetNum(numLookNatural, Ini.Get(ini, Section, "LookNatural", "0"), 0m);
            SetNum(numLookNight, Ini.Get(ini, Section, "LookNightVision", "0"), 0m);
            SetNum(numLookHalation, Ini.Get(ini, Section, "LookHalation", "0"), 0m);
            SelectIndex(cmbMbShutter, ToInt(Ini.Get(ini, Section, "MotionBlurShutter", "0"), 0));
            SelectIndex(cmbMbQuality, ToInt(Ini.Get(ini, Section, "MotionBlurQuality", "0"), 0));
            SelectIndex(cmbMbEven, ToInt(Ini.Get(ini, Section, "EvenMotionBlur", "1"), 1));
            SelectIndex(cmbModKey, ToInt(Ini.Get(ini, Section, "ModToggleKey", "0"), 0));
            chkRt.Checked = ToInt(Ini.Get(ini, Section, "RayTracing", "0"), 0) != 0;
            SelectIndex(cmbRtView, ToInt(Ini.Get(ini, Section, "RtPocView", "2"), 2));
            SetNum(numRtRays, Ini.Get(ini, Section, "RtPocRays", "2"), 2m);
            SetNum(numRtIntensity, Ini.Get(ini, Section, "RtPocIntensity", "100"), 100m);
            SelectIndex(cmbRtSpecOcc, ToInt(Ini.Get(ini, Section, "RtPocSpecOcc", "1"), 1));
            SetNum(numRtSpecOccRadius, Ini.Get(ini, Section, "RtPocSpecOccRadius", "1.5"), 1.5m);
            SelectIndex(cmbRtDenoise, ToInt(Ini.Get(ini, Section, "RtPocDenoise", "1"), 1));
            SelectIndex(cmbRtGhosts, ToInt(Ini.Get(ini, Section, "RtPocGhosts", "1"), 1));
            SelectIndex(cmbRtMemory, ToInt(Ini.Get(ini, Section, "RtPocMemory", "1"), 1));
            SelectIndex(cmbRtUnflagged, ToInt(Ini.Get(ini, Section, "RtPocUnflagged", "1"), 1));
            SelectIndex(cmbRtAim, ToInt(Ini.Get(ini, Section, "RtPocAim", "0"), 0));
            SelectIndex(cmbRtOffscreen, ToInt(Ini.Get(ini, Section, "RtPocShadowMap", "1"), 1) != 0 ? 1 : 0);
            SelectIndex(cmbRtMaterials, ToInt(Ini.Get(ini, Section, "RtPocMaterialsLive", "1"), 1) != 0 ? 1 : 0);
            SelectIndex(cmbRtLampViews, ToInt(Ini.Get(ini, Section, "RtPocLampViews", "0"), 0) != 0 ? 1 : 0);
            SelectIndex(cmbRtWiderCulling, Math.Max(0, Math.Min(2, ToInt(Ini.Get(ini, Section, "RtPocWiderCulling", "0"), 0))));
            SelectIndex(cmbRtShine, ToInt(Ini.Get(ini, Section, "RtPocShine", "0"), 0) != 0 ? 1 : 0);
            SelectIndex(cmbRtSunSoft, ToInt(Ini.Get(ini, Section, "RtPocSunSoft", "0"), 0) != 0 ? 1 : 0);
            SelectIndex(cmbRtGlass, ToInt(Ini.Get(ini, Section, "RtPocGlass", "0"), 0) != 0 ? 1 : 0);
            chkRtShadows.Checked = ToInt(Ini.Get(ini, Section, "RtPocShadows", "0"), 0) != 0;
            SetNum(numRtShadowStrength, Ini.Get(ini, Section, "RtPocShadowStrength", "100"), 100m);
            SelectIndex(cmbRtShadowFilter, ToInt(Ini.Get(ini, Section, "RtPocShadowFilter", "1"), 1));
            chkRtAo.Checked = ToInt(Ini.Get(ini, Section, "RtPocAo", "0"), 0) != 0;
            SetNum(numRtAoStrength, Ini.Get(ini, Section, "RtPocAoStrength", "100"), 100m);
            SetNum(numRtAoRadius, Ini.Get(ini, Section, "RtPocAoRadius", "0.6"), 0.6m);
            SelectIndex(cmbRtAoHistory, ToInt(Ini.Get(ini, Section, "RtPocAoHistory", "1"), 1));
            chkRtGi.Checked = ToInt(Ini.Get(ini, Section, "RtPocGi", "0"), 0) != 0;
            SetNum(numRtGiIntensity, Ini.Get(ini, Section, "RtPocGiIntensity", "100"), 100m);
            SetNum(numRtGiRays, Ini.Get(ini, Section, "RtPocGiRays", "2"), 2m);
            SelectIndex(cmbRtAlbedoUse, ToInt(Ini.Get(ini, Section, "RtPocAlbedoUse", "1"), 1));
            SetNum(numRtGiFade, Ini.Get(ini, Section, "RtPocGiFade", "80"), 80m);
            SetNum(numRtGiBounceLimit, Ini.Get(ini, Section, "RtPocGiBounceLimit", "200"), 200m);
            SelectIndex(cmbRtGiDenoise, ToInt(Ini.Get(ini, Section, "RtPocGiDenoise", "0"), 0));
            SetNum(numRtGiFrames, Ini.Get(ini, Section, "RtPocGiFrames", "64"), 64m);
            SelectIndex(cmbRtGiSvgf, ToInt(Ini.Get(ini, Section, "RtPocGiSvgf", "1"), 1));
            SelectIndex(cmbRtGameNormals, ToInt(Ini.Get(ini, Section, "RtPocGameNormals", "1"), 1));
            SelectIndex(cmbRtKey, ToInt(Ini.Get(ini, Section, "RtToggleKey", "3"), 3));
        }

        void ResetDisplayControls()
        {
            SelectIndex(cmbOutputMode, 0); SelectIndex(cmbToneMap, 1); SelectIndex(cmbPeakSource, 0);
            numPeakNits.Value = 1000; numGameNits.Value = 203; numUiNits.Value = 203;
            numExposure.Value = 1; numHighlights.Value = 50; numShadows.Value = 50; numContrast.Value = 50; numSaturation.Value = 50;
            numSceneGrade.Value = 100; numHighSat.Value = 50; numBlowout.Value = 0; numFlare.Value = 0;
            numCone.Value = 50; chkExpMatch.Checked = true; numSlope.Value = 100;
            SelectIndex(cmbCas, 2); numCasStrength.Value = 100;
            numFilmGrain.Value = 100; numBloomStrength.Value = 100; numBloomThreshold.Value = 100; numBloomSize.Value = 100;
            SelectIndex(cmbAspect, 1);
            numCompareSplit.Value = 0; SelectIndex(cmbCompareKey, 1);
            ResetBeyondUltraControls();
            ResetLooksControls();
            ResetMotionBlurControls();
            SelectIndex(cmbModKey, 0);
            ResetRtControls();
        }

        List<string[]> CollectSettings()
        {
            List<string[]> values = new List<string[]>();
                values.Add(new string[] { "UpscalerBackend", cmbUpscaler.SelectedIndex.ToString() });
                values.Add(new string[] { "DLSSMode", chkUpscale.Checked ? "1" : "0" });
                // A low render scale without DLSS/FSR would only blur the game's own TAA.
                // Dec 8 2026 (code skim L1): "1" (Native AA: the add-on writes 1.0), not "0" (game setting), which left an
                // earlier low value such as 0.334 in GraphicOptions.JSON.
                values.Add(new string[] { "ResolutionScalePreset", chkUpscale.Checked ? cmbScale.SelectedIndex.ToString() : "1" });
                values.Add(new string[] { "FSRVersion", cmbFsrVersion.SelectedIndex.ToString() });
                values.Add(new string[] { "DLSSPreset", cmbDlssPreset.SelectedIndex.ToString() });
                values.Add(new string[] { "JitterPattern", cmbJitter.SelectedIndex.ToString() });
                values.Add(new string[] { "TextureSharpness", cmbTexSharp.SelectedIndex.ToString() });
                values.Add(new string[] { "FSRBrightPixelStability", NumText(numFsrBright) });
                values.Add(new string[] { "FSRThinObjectStability", NumText(numFsrThin) });
                values.Add(new string[] { "WetSurfaceMask", cmbWetMask.SelectedIndex.ToString() });
                // Fixed values that match how Detroit renders (no longer user options).
                values.Add(new string[] { "FSRJitterMode", "3" });
                values.Add(new string[] { "FSRJitterCancel", "0" });
                values.Add(new string[] { "DLSSJitterMode", "3" });
                values.Add(new string[] { "DLSSMVJittered", "0" });
                values.Add(new string[] { "UncapFps", chkUncap.Checked ? "1" : "0" });
                values.Add(new string[] { "DLAASharpening", ((int)numSharp.Value).ToString() });
                values.Add(new string[] { "SSGIEnabled", chkGi.Checked ? "1" : "0" });
                values.Add(new string[] { "SSGIQuality", cmbGiQuality.SelectedIndex.ToString() });
                values.Add(new string[] { "SSGIResolution", cmbGiRes.SelectedIndex.ToString() });
                values.Add(new string[] { "SSGIMethod", cmbGiMethod.SelectedIndex.ToString() });
                values.Add(new string[] { "SSGINormals", cmbGiNormals.SelectedIndex.ToString() });
                values.Add(new string[] { "SSGIIntensity", NumText(numGiIntensity) });
                values.Add(new string[] { "SSGISecondBounce", NumText(numGiBounce) });
                values.Add(new string[] { "SSGIFadeDistance", NumText(numGiFade) });
                values.Add(new string[] { "SSGIBounceLimit", NumText(numGiBounceLimit) });
                values.Add(new string[] { "SSGIRadius", NumText(numGiRadius) });
                values.Add(new string[] { "SSGIThickness", NumText(numGiThickness) });
                values.Add(new string[] { "SSGIAmbientOcclusion", NumText(numGiAo) });
                values.Add(new string[] { "SSGITemporalSmoothing", NumText(numGiSmooth) });
                values.Add(new string[] { "DenoiseMode", cmbGiDenoise.SelectedIndex.ToString() });
                values.Add(new string[] { "SSGIDenoiser", cmbGiDenoiser.SelectedIndex.ToString() });
                values.Add(new string[] { "ContactShadows", chkContact.Checked ? "1" : "0" });
                values.Add(new string[] { "ContactShadowsStrength", NumText(numContactStrength) });
                values.Add(new string[] { "ContactShadowsLength", cmbContactLength.SelectedIndex.ToString() });
                values.Add(new string[] { "ContactShadowsFlickerFilter", cmbContactFilter.SelectedIndex.ToString() });
                values.Add(new string[] { "ContactShadowsLamps", cmbContactLamps.SelectedIndex.ToString() });
                values.Add(new string[] { "ContactShadowsBeforeGlass", cmbContactGlass.SelectedIndex.ToString() });
                values.Add(new string[] { "SkinDetail", NumText(numSkinDetail) });
                values.Add(new string[] { "SkinSoftness", NumText(numSkinSoftness) });
                values.Add(new string[] { "SkinShine", NumText(numSkinShine) });
                values.Add(new string[] { "SkinQuality", cmbSkinQuality.SelectedIndex.ToString() });
                values.Add(new string[] { "SkinColorBleed", NumText(numSkinBleed) });
                values.Add(new string[] { "SSSREnabled", chkSssr.Checked ? "1" : "0" });
                values.Add(new string[] { "SSSRRays", ((int)numSssrRays.Value - 1).ToString() });
                values.Add(new string[] { "SSSRIntensity", NumText(numSssrIntensity) });
                values.Add(new string[] { "SSSRThickness", NumText(numSssrThickness) });
                values.Add(new string[] { "SSSRIterations", NumText(numSssrSteps) });
                values.Add(new string[] { "SSSRRoughnessShortcuts", cmbSssrShortcuts.SelectedIndex.ToString() });
                values.Add(new string[] { "SSSREarlyExit", cmbSssrEarlyExit.SelectedIndex.ToString() });
                values.Add(new string[] { "SSSRReflectUnflagged", cmbSssrUnflagged.SelectedIndex.ToString() });
                values.Add(new string[] { "SSSRUnflaggedRays", cmbSssrUnflaggedRays.SelectedIndex.ToString() });
                values.Add(new string[] { "CubemapOcclusion", cmbCubeOcclusion.SelectedIndex.ToString() });
                values.Add(new string[] { "CubemapOcclusionStrength", NumText(numCubeOccStrength) });
                values.Add(new string[] { "CubemapOcclusionRadius", NumText(numCubeOccRadius) });
                values.Add(new string[] { "CubemapContactHardening", cmbCubeHardening.SelectedIndex.ToString() });
                values.Add(new string[] { "CubemapContactHardeningStrength", NumText(numCubeHardStrength) });
                values.Add(new string[] { "SSSRDenoiser", cmbSssrDenoiser.SelectedIndex.ToString() });
                values.Add(new string[] { "SSSRDenoiseStability", NumText(numSssrDenoiseStability) });
                values.Add(new string[] { "SSSRDenoiseSharpness", NumText(numSssrDenoiseSharpness) });
                values.Add(new string[] { "SSSRCache", cmbSssrCache.SelectedIndex.ToString() });
                values.Add(new string[] { "SSSRCacheUnflagged", cmbSssrCacheUnflagged.SelectedIndex.ToString() });
                values.Add(new string[] { "SSSRCacheQuality", cmbSssrCacheQuality.SelectedIndex.ToString() });
                values.Add(new string[] { "SSSRCacheIntensity", NumText(numSssrCacheStrength) });
                values.Add(new string[] { "SSSRCacheSharp", cmbSssrCacheSharp.SelectedIndex.ToString() });
                values.Add(new string[] { "SSSRCacheLookups", cmbSssrCacheLookups.SelectedIndex.ToString() });
                values.Add(new string[] { "SSSRCacheLayers", cmbSssrCacheLayers.SelectedIndex.ToString() });
                values.Add(new string[] { "SSSRCacheLifetime", cmbSssrCacheLifetime.SelectedIndex.ToString() });
                values.Add(new string[] { "SSSRCacheMaxAge", NumText(numSssrCacheAge) });
                values.Add(new string[] { "AOSource", chkAo.Checked ? (cmbAoMethod.SelectedIndex + 1).ToString() : "0" });
                values.Add(new string[] { "AOQuality", cmbAoQuality.SelectedIndex.ToString() });
                values.Add(new string[] { "AORadius", NumText(numAoRadius) });
                values.Add(new string[] { "AOStrength", NumText(numAoStrength) });
                values.Add(new string[] { "AOTemporalFilter", cmbAoTemporal.SelectedIndex.ToString() });
                values.Add(new string[] { "AOSkipGamePasses", cmbAoSkip.SelectedIndex.ToString() });
                values.Add(new string[] { "AOColorBounce", cmbAoBounce.SelectedIndex.ToString() });
                values.Add(new string[] { "DepthOfFieldMode", cmbDofMode.SelectedIndex.ToString() });
                values.Add(new string[] { "DepthOfFieldQuality", cmbDofQuality.SelectedIndex.ToString() });
                values.Add(new string[] { "DepthOfFieldFocusDistance", NumText(numDofFocus) });
                values.Add(new string[] { "DepthOfFieldBlurRadius", NumText(numDofBlur) });
                values.Add(new string[] { "DepthOfFieldFarStrength", NumText(numDofFar) });
                values.Add(new string[] { "DepthOfFieldVanillaTransition", NumText(numDofTransition) });
            return values;
        }

        void ShowPage(int index)
        {
            for (int i = 0; i < pages.Count; i++)
            {
                pages[i].Panel.Visible = i == index;
                pages[i].Nav.Selected = i == index;
            }
            Relayout();
            pages[index].Panel.Focus();
        }

        // Stacks the visible rows inside each card and the cards inside each page.
        void Relayout()
        {
            if (pages.Count == 0) return;
            int cw = Math.Min(S(780), contentHost.ClientSize.Width - S(48) - SystemInformation.VerticalScrollBarWidth);
            if (cw < S(440)) cw = S(440);
            int inner = cw - S(36);
            foreach (Page page in pages)
            {
                page.Panel.SuspendLayout();
                int oy = page.Panel.AutoScrollPosition.Y;
                int y = S(6);
                foreach (Block b in page.Blocks)
                {
                    bool cardShown = b.Visible == null || b.Visible();
                    if (b.Card.Visible != cardShown) b.Card.Visible = cardShown;
                    if (!cardShown) continue;
                    bool on = b.Switch == null || b.Switch.Checked;
                    if (b.Switch != null) b.Switch.SetBounds(S(18), S(10), cw - S(36) - S(130), S(28));
                    string grey = "";
                    if (b.GreyedBy != null)
                    {
                        try { grey = b.GreyedBy() ?? ""; }
                        catch (NullReferenceException) { grey = ""; }   // controls not all created yet
                    }
                    bool greyed = grey.Length > 0;
                    if (b.Switch != null && b.Switch.Enabled == greyed) b.Switch.Enabled = !greyed;
                    if (b.AdvancedLink != null)
                    {
                        bool hasAdvanced = false;
                        foreach (Row other in rows)
                        {
                            if (other.Block == b && other.Advanced && (other.Applies == null || other.Applies()))
                                hasAdvanced = true;
                        }
                        b.AdvancedLink.SetBounds(cw - S(18) - S(122), S(13), S(122), S(22));
                        b.AdvancedLink.Visible = on && hasAdvanced;
                        b.AdvancedLink.Text = b.ShowAdvanced ? "Advanced ▾" : "Advanced ▸";
                    }
                    int cy = b.HeaderHeight;
                    if (b.GreyNote != null)
                    {
                        if (greyed)
                        {
                            if (b.GreyNote.Text != grey) b.GreyNote.Text = grey;
                            int nh = TextRenderer.MeasureText(grey, b.GreyNote.Font, new Size(inner, 0),
                                TextFormatFlags.WordBreak | TextFormatFlags.NoPrefix).Height + S(4);
                            b.GreyNote.SetBounds(S(18), cy - S(4), inner, nh);
                            cy += nh + S(2);
                        }
                        if (b.GreyNote.Visible != greyed) b.GreyNote.Visible = greyed;
                    }
                    foreach (Row row in rows)
                    {
                        if (row.Block != b) continue;
                        bool advancedOpen = !row.Advanced || b.ShowAdvanced;
                        bool show = on && advancedOpen && (row.Applies == null || row.Applies());
                        row.Panel.Visible = show;
                        if (!show) continue;
                        row.Panel.SetBounds(S(18), cy, inner, S(34));
                        cy += S(34) + S(2);
                        // Greyed card: its rows stay visible (values kept) but can't be changed.
                        bool rowGrey = greyed && !row.KeepWhenGreyed;
                        if (row.Input != null && row.Input.Enabled == rowGrey) row.Input.Enabled = !rowGrey;
                        if (row.ResetMark != null && row.ResetMark.Enabled == rowGrey) row.ResetMark.Enabled = !rowGrey;
                        if (row.Caption != null)
                        {
                            Color want = rowGrey ? Theme.Dim : Theme.RoleColor(row.Caption.Tag as string);
                            if (row.Caption.ForeColor != want) row.Caption.ForeColor = want;
                        }
                    }
                    int h;
                    if (b.OnResize != null) b.OnResize(cw);
                    if (b.FixedHeight > 0)
                    {
                        h = b.FixedHeight;
                    }
                    else if (b.Flow != null)
                    {
                        b.Flow.Width = inner;
                        b.Flow.Height = b.Flow.GetPreferredSize(new Size(inner, 0)).Height;
                        h = b.Flow.Top + b.Flow.Height + S(12);
                    }
                    else
                    {
                        h = cy + S(10);
                    }
                    b.Card.SetBounds(S(24), y + oy, cw, h);
                    y += h + S(14);
                }
                page.Panel.AutoScrollMinSize = new Size(0, y + S(10));
                page.Panel.ResumeLayout();
            }
        }

        // ---------------------------------------------------------------- appearance
        void SetAppearance(int surface, Color accent)
        {
            Theme.Set(surface, accent);
            accentPicker.Selected = accent;
            ApplyTheme();
            try
            {
                Ini.Set(configPath, "Launcher", "Surface", Theme.Surface.ToString());
                Ini.Set(configPath, "Launcher", "Accent", Theme.Hex(accent));
            }
            catch (Exception) { }
        }

        void PickCustomColour()
        {
            using (ColorDialog dlg = new ColorDialog())
            {
                dlg.Color = Theme.Accent;
                dlg.FullOpen = true;
                if (dlg.ShowDialog(this) == DialogResult.OK) SetAppearance(Theme.Surface, dlg.Color);
            }
        }

        void ApplyTheme()
        {
            BackColor = Theme.Bg;
            ForeColor = Theme.Text;
            Recolor(this);
            Relayout();   // puts the greyed-out cards' dimmed captions back (Recolor resets them)
            ApplyTitleBar();
            Icon = Logo.MakeIcon(32);
            Invalidate(true);
        }

        void Recolor(Control root)
        {
            foreach (Control c in root.Controls)
            {
                string tag = c.Tag as string;
                GradientPanel gp = c as GradientPanel;
                if (gp != null)
                    c.BackColor = gp.IsSidebar ? Theme.Sidebar : Theme.Bg;
                else if (c is RoundPanel)
                    c.BackColor = tag == "field" ? Theme.Field : Theme.Card;
                else if (c is Label && tag != null)
                    c.ForeColor = Theme.RoleColor(tag);
                else if (c is TextBox)
                {
                    c.BackColor = Theme.Field;
                    c.ForeColor = Theme.Text;
                }
                c.Invalidate();
                Recolor(c);
            }
        }

        // Turning the mod off renames the two add-ons so ReShade no longer loads them.
        void OnModEnabledChanged()
        {
            if (updatingMod || loading) return;
            if (!IsGameFolder(txtFolder.Text)) return;
            bool enable = chkModEnabled.Checked;
            if (!EnsureGameClosed())
            {
                updatingMod = true; chkModEnabled.Checked = !enable; updatingMod = false;
                return;
            }
            try
            {
                // Without the mod the game must not keep a low render scale from an upscaling preset.
                if (!enable)
                {
                    string json = Path.Combine(txtFolder.Text, "GraphicOptions.JSON");
                    if (File.Exists(json))
                    {
                        string text = File.ReadAllText(json);
                        string fixedText = Regex.Replace(text, "(\"RESOLUTION_SCALING\"\\s*:\\s*)[-+0-9.eE]+", "${1}1.0");
                        if (fixedText != text) Ini.SafeWriteAllText(json, fixedText);
                    }
                }
                // Both add-ons or neither (Dec 5 2026 review): if the second rename fails (a locked file), the first is
                // put back, so the mod is never left half on.
                var moved = new List<KeyValuePair<string, string>>();
                try
                {
                    for (int i = 0; i < 2; i++)
                    {
                        string path = Path.Combine(txtFolder.Text, ModFiles[i]);
                        string off = path + ".off";
                        if (enable && File.Exists(off))
                        {
                            if (File.Exists(path)) File.Delete(path);
                            File.Move(off, path);
                            moved.Add(new KeyValuePair<string, string>(off, path));
                        }
                        else if (!enable && File.Exists(path))
                        {
                            if (File.Exists(off)) File.Delete(off);
                            File.Move(path, off);
                            moved.Add(new KeyValuePair<string, string>(path, off));
                        }
                    }
                }
                catch
                {
                    for (int k = moved.Count - 1; k >= 0; k--)
                    {
                        try { File.Move(moved[k].Value, moved[k].Key); } catch (Exception) { }
                    }
                    throw;
                }
                if (enable)
                {
                    // The add-on that was turned off may be the other build than the Ray tracing switch wants.
                    modDisabled = false;
                    string syncError = SyncEffectsAddon();
                    if (syncError.Length > 0)
                        MessageBox.Show(this, "Could not switch the mod's ray-tracing version in the game folder:\n" + syncError, Text);
                }
            }
            catch (UnauthorizedAccessException)
            {
                ReportAccessDenied();
            }
            catch (Exception ex)
            {
                MessageBox.Show(this, "Could not change the mod state:\n" + ex.Message, Text);
            }
            RefreshStatus();
        }

        void OnLargeTextChanged()
        {
            if (loading) return;
            try
            {
                Ini.Set(configPath, "Launcher", "LargeText", chkLarge.Checked ? "1" : "0");
            }
            catch (Exception) { }
            Application.Restart();
        }

        // ------------------------------------------------------- startup / config
        void Initialise()
        {
            string folder = Ini.Get(configPath, "Launcher", "GameFolder", "");
            string app = Ini.Get(configPath, "Launcher", "EpicApp", "");
            if (!IsGameFolder(folder))
            {
                FindGame(out folder, out app);
            }
            epicAppName = app;
            chkEpic.Checked = Ini.Get(configPath, "Launcher", "UseEpic", "1") != "0";
            chkAutoPatch.Checked = Ini.Get(configPath, "Launcher", "AutoPatch", "1") != "0";
            SetGameFolder(folder);
            loading = false;
        }

        static bool IsGameFolder(string folder)
        {
            return !string.IsNullOrEmpty(folder) && File.Exists(Path.Combine(folder, "DetroitBecomeHuman.exe"));
        }

        void FindGame(out string folder, out string app)
        {
            folder = ""; app = "";
            string manifests = Path.Combine(
                Environment.GetFolderPath(Environment.SpecialFolder.CommonApplicationData),
                @"Epic\EpicGamesLauncher\Data\Manifests");
            try
            {
                if (Directory.Exists(manifests))
                {
                    foreach (string file in Directory.GetFiles(manifests, "*.item"))
                    {
                        string text = File.ReadAllText(file);
                        if (text.IndexOf("DetroitBecomeHuman.exe", StringComparison.OrdinalIgnoreCase) < 0) continue;
                        Match loc = Regex.Match(text, "\"InstallLocation\"\\s*:\\s*\"([^\"]+)\"");
                        Match name = Regex.Match(text, "\"AppName\"\\s*:\\s*\"([^\"]+)\"");
                        if (!loc.Success) continue;
                        string candidate = loc.Groups[1].Value.Replace("\\\\", "\\");
                        if (IsGameFolder(candidate))
                        {
                            folder = candidate;
                            if (name.Success) app = name.Groups[1].Value;
                            return;
                        }
                    }
                }
            }
            catch (Exception) { }
            string[] guesses = new string[] {
                @"C:\SSD Games\DetroitBecomeHuman",
                @"C:\Program Files\Epic Games\DetroitBecomeHuman",
                @"C:\Program Files (x86)\Epic Games\DetroitBecomeHuman",
                @"D:\Epic Games\DetroitBecomeHuman",
                @"D:\Games\DetroitBecomeHuman",
                @"E:\Games\DetroitBecomeHuman"
            };
            foreach (string g in guesses)
            {
                if (IsGameFolder(g)) { folder = g; return; }
            }
        }

        void BrowseForGame()
        {
            FolderBrowserDialog dlg = new FolderBrowserDialog();
            dlg.Description = "Choose the folder that contains DetroitBecomeHuman.exe";
            if (IsGameFolder(txtFolder.Text)) dlg.SelectedPath = txtFolder.Text;
            if (dlg.ShowDialog(this) != DialogResult.OK) return;
            if (!IsGameFolder(dlg.SelectedPath))
            {
                MessageBox.Show(this, "DetroitBecomeHuman.exe was not found in that folder.", Text);
                return;
            }
            // Dec 8 2026 (code skim L6): the Epic app name follows the chosen folder (Launch must not start the Epic
            // copy when another copy was picked).
            string epicFolder, epicApp;
            FindGame(out epicFolder, out epicApp);
            bool sameAsEpic = epicFolder.Length > 0 && string.Equals(
                Path.GetFullPath(epicFolder).TrimEnd('\\'), Path.GetFullPath(dlg.SelectedPath).TrimEnd('\\'),
                StringComparison.OrdinalIgnoreCase);
            epicAppName = sameAsEpic ? epicApp : "";
            SetGameFolder(dlg.SelectedPath);
        }

        void SetGameFolder(string folder)
        {
            txtFolder.Text = folder ?? "";
            SaveLauncherConfig();
            LoadSettings();
            RefreshStatus();
        }

        void SaveLauncherConfig()
        {
            if (loading && txtFolder.Text.Length == 0) return;
            try
            {
                Ini.Set(configPath, "Launcher", "GameFolder", txtFolder.Text);
                Ini.Set(configPath, "Launcher", "EpicApp", epicAppName);
                Ini.Set(configPath, "Launcher", "UseEpic", chkEpic.Checked ? "1" : "0");
                Ini.Set(configPath, "Launcher", "AutoPatch", chkAutoPatch.Checked ? "1" : "0");
            }
            catch (Exception) { }
        }

        // ------------------------------------------------------------ settings
        string ReShadeIni { get { return Path.Combine(txtFolder.Text, "ReShade.ini"); } }

        static int ToInt(string text, int fallback)
        {
            float value;
            if (float.TryParse(text, System.Globalization.NumberStyles.Float,
                System.Globalization.CultureInfo.InvariantCulture, out value))
                return (int)Math.Round(value);
            return fallback;
        }

        static void SetNum(NumBox box, string text, decimal fallback)
        {
            decimal value = fallback;
            float parsed;
            // Dec 10 2026 review: clamped as a number first. A huge value (an edited or imported preset, or
            // "Infinity") made (decimal) throw, which stopped the settings from loading.
            if (float.TryParse(text, System.Globalization.NumberStyles.Float,
                System.Globalization.CultureInfo.InvariantCulture, out parsed) && !float.IsNaN(parsed))
            {
                double d = Math.Max((double)box.Minimum, Math.Min((double)box.Maximum, (double)parsed));
                value = (decimal)(float)d;   // through float, so "0.6" stays 0.6 as before
            }
            box.Value = Math.Max(box.Minimum, Math.Min(box.Maximum, value));
        }

        static string NumText(NumBox box)
        {
            return box.Value.ToString(System.Globalization.CultureInfo.InvariantCulture);
        }

        static void SelectIndex(Choice box, int index)
        {
            if (index < 0 || index >= box.Count) index = 0;
            box.SelectedIndex = index;
        }

        DateTime lastIniWrite = DateTime.MinValue;

        DateTime IniWriteTime()
        {
            try { return File.Exists(ReShadeIni) ? File.GetLastWriteTimeUtc(ReShadeIni) : DateTime.MinValue; }
            catch (Exception) { return DateTime.MinValue; }
        }

        void ReloadIfIniChanged()
        {
            if (!IsGameFolder(txtFolder.Text) || GameRunning()) return;
            FlushPendingSave();   // Dec 10 2026 review: a waiting slider change is saved first, as it was before
            DateTime now = IniWriteTime();
            if (now != DateTime.MinValue && now != lastIniWrite) LoadSettings();
        }

        void LoadSettings()
        {
            // Dec 10 2026 review: the controls are about to show the file's values, so a waiting save is dropped.
            pendingSave = false;
            if (settingsSaveTimer != null) settingsSaveTimer.Stop();
            bool was = loading;
            loading = true;
            // Dec 10 2026 review: try/finally, so an error while reading leaves "loading" as it was (before, every
            // later change was silently ignored).
            try
            {
                string ini = ReShadeIni;
                lastIniWrite = IniWriteTime();
                SelectIndex(cmbUpscaler, ToInt(Ini.Get(ini, Section, "UpscalerBackend", "0"), 0));
                if (!hasNvidia) SelectIndex(cmbUpscaler, 1);
                chkUpscale.Checked = ToInt(Ini.Get(ini, Section, "DLSSMode", "1"), 1) != 0;
                // With upscaling off the game is given "Game setting"; the preset
                // chosen for upscaling is remembered by the launcher.
                int scale = ToInt(Ini.Get(ini, Section, "ResolutionScalePreset", "1"), 1);
                if (!chkUpscale.Checked) scale = ToInt(Ini.Get(configPath, "Launcher", "ScalePreset", "1"), 1);
                SelectIndex(cmbScale, scale);
                SelectIndex(cmbFsrVersion, ToInt(Ini.Get(ini, Section, "FSRVersion", "0"), 0));
                SelectIndex(cmbDlssPreset, ToInt(Ini.Get(ini, Section, "DLSSPreset", "10"), 10));
                SelectIndex(cmbJitter, ToInt(Ini.Get(ini, Section, "JitterPattern", "0"), 0));
                SelectIndex(cmbTexSharp, ToInt(Ini.Get(ini, Section, "TextureSharpness", "0"), 0));
                SetNum(numFsrBright, Ini.Get(ini, Section, "FSRBrightPixelStability", "0"), 0m);
                SetNum(numFsrThin, Ini.Get(ini, Section, "FSRThinObjectStability", "0"), 0m);
                SelectIndex(cmbWetMask, ToInt(Ini.Get(ini, Section, "WetSurfaceMask", "1"), 1));
                chkUncap.Checked = ToInt(Ini.Get(ini, Section, "UncapFps", "0"), 0) != 0;
                chkGi.Checked = ToInt(Ini.Get(ini, Section, "SSGIEnabled", "0"), 0) != 0;
                SelectIndex(cmbGiQuality, ToInt(Ini.Get(ini, Section, "SSGIQuality", "3"), 3));
                SelectIndex(cmbGiRes, ToInt(Ini.Get(ini, Section, "SSGIResolution", "0"), 0));
                SelectIndex(cmbGiMethod, ToInt(Ini.Get(ini, Section, "SSGIMethod", "2"), 2));
                SelectIndex(cmbGiNormals, ToInt(Ini.Get(ini, Section, "SSGINormals", "1"), 1));
                SetNum(numGiIntensity, Ini.Get(ini, Section, "SSGIIntensity", "115"), 115m);
                SetNum(numGiBounce, Ini.Get(ini, Section, "SSGISecondBounce", "100"), 100m);
                SetNum(numGiFade, Ini.Get(ini, Section, "SSGIFadeDistance", "300"), 300m);
                SetNum(numGiBounceLimit, Ini.Get(ini, Section, "SSGIBounceLimit", "1000"), 1000m);
                SetNum(numGiRadius, Ini.Get(ini, Section, "SSGIRadius", "1.5"), 1.5m);
                SetNum(numGiThickness, Ini.Get(ini, Section, "SSGIThickness", "0.3"), 0.3m);
                SetNum(numGiAo, Ini.Get(ini, Section, "SSGIAmbientOcclusion", "0"), 0m);
                SetNum(numGiSmooth, Ini.Get(ini, Section, "SSGITemporalSmoothing", "95"), 95m);
                SelectIndex(cmbGiDenoise, ToInt(Ini.Get(ini, Section, "DenoiseMode", "0"), 0));
                SelectIndex(cmbGiDenoiser, ToInt(Ini.Get(ini, Section, "SSGIDenoiser", "1"), 1));
                SelectIndex(cmbAoDenoise, cmbGiDenoise.SelectedIndex);
                chkContact.Checked = ToInt(Ini.Get(ini, Section, "ContactShadows", "0"), 0) != 0;
                SetNum(numContactStrength, Ini.Get(ini, Section, "ContactShadowsStrength", "100"), 100m);
                SelectIndex(cmbContactLength, ToInt(Ini.Get(ini, Section, "ContactShadowsLength", "1"), 1));
                SelectIndex(cmbContactFilter, ToInt(Ini.Get(ini, Section, "ContactShadowsFlickerFilter", "1"), 1));
                SelectIndex(cmbContactLamps, ToInt(Ini.Get(ini, Section, "ContactShadowsLamps", "0"), 0));
                SelectIndex(cmbContactGlass, ToInt(Ini.Get(ini, Section, "ContactShadowsBeforeGlass", "1"), 1));
                SetNum(numSkinDetail, Ini.Get(ini, Section, "SkinDetail", "0"), 0m);
                SetNum(numSkinSoftness, Ini.Get(ini, Section, "SkinSoftness", "100"), 100m);
                SetNum(numSkinShine, Ini.Get(ini, Section, "SkinShine", "100"), 100m);
                SelectIndex(cmbSkinQuality, ToInt(Ini.Get(ini, Section, "SkinQuality", "0"), 0));
                SetNum(numSkinBleed, Ini.Get(ini, Section, "SkinColorBleed", "0"), 0m);
                chkSssr.Checked = ToInt(Ini.Get(ini, Section, "SSSREnabled", "0"), 0) != 0;
                // The ini stores rays per pixel minus one (0 = 1 ray).
                numSssrRays.Value = Math.Max(1, Math.Min(16, ToInt(Ini.Get(ini, Section, "SSSRRays", "1"), 1) + 1));
                SetNum(numSssrIntensity, Ini.Get(ini, Section, "SSSRIntensity", "100"), 100m);
                SetNum(numSssrThickness, Ini.Get(ini, Section, "SSSRThickness", "4"), 4m);
                SetNum(numSssrSteps, Ini.Get(ini, Section, "SSSRIterations", "128"), 128m);
                SelectIndex(cmbSssrShortcuts, ToInt(Ini.Get(ini, Section, "SSSRRoughnessShortcuts", "1"), 1));
                SelectIndex(cmbSssrEarlyExit, ToInt(Ini.Get(ini, Section, "SSSREarlyExit", "0"), 0) != 0 ? 1 : 0);
                SelectIndex(cmbSssrUnflagged, ToInt(Ini.Get(ini, Section, "SSSRReflectUnflagged", "1"), 1));
                SelectIndex(cmbSssrUnflaggedRays, ToInt(Ini.Get(ini, Section, "SSSRUnflaggedRays", "0"), 0));
                SelectIndex(cmbCubeOcclusion, ToInt(Ini.Get(ini, Section, "CubemapOcclusion", "0"), 0));
                SetNum(numCubeOccStrength, Ini.Get(ini, Section, "CubemapOcclusionStrength", "100"), 100m);
                SetNum(numCubeOccRadius, Ini.Get(ini, Section, "CubemapOcclusionRadius", "1"), 1m);
                SelectIndex(cmbCubeHardening, ToInt(Ini.Get(ini, Section, "CubemapContactHardening", "0"), 0));
                SetNum(numCubeHardStrength, Ini.Get(ini, Section, "CubemapContactHardeningStrength", "100"), 100m);
                SelectIndex(cmbSssrDenoiser, ToInt(Ini.Get(ini, Section, "SSSRDenoiser", "1"), 1));
                SetNum(numSssrDenoiseStability, Ini.Get(ini, Section, "SSSRDenoiseStability", "100"), 100m);
                SetNum(numSssrDenoiseSharpness, Ini.Get(ini, Section, "SSSRDenoiseSharpness", "100"), 100m);
                SelectIndex(cmbSssrCache, ToInt(Ini.Get(ini, Section, "SSSRCache", "0"), 0));
                SelectIndex(cmbSssrCacheUnflagged, ToInt(Ini.Get(ini, Section, "SSSRCacheUnflagged", "1"), 1));
                SelectIndex(cmbSssrCacheQuality, ToInt(Ini.Get(ini, Section, "SSSRCacheQuality", "1"), 1));
                SetNum(numSssrCacheStrength, Ini.Get(ini, Section, "SSSRCacheIntensity", "100"), 100m);
                SelectIndex(cmbSssrCacheSharp, ToInt(Ini.Get(ini, Section, "SSSRCacheSharp", "1"), 1));
                SelectIndex(cmbSssrCacheLookups, ToInt(Ini.Get(ini, Section, "SSSRCacheLookups", "1"), 1));
                SelectIndex(cmbSssrCacheLayers, ToInt(Ini.Get(ini, Section, "SSSRCacheLayers", "0"), 0));
                SelectIndex(cmbSssrCacheLifetime, ToInt(Ini.Get(ini, Section, "SSSRCacheLifetime", "0"), 0));
                SetNum(numSssrCacheAge, Ini.Get(ini, Section, "SSSRCacheMaxAge", "300"), 300m);
                int aoSource = ToInt(Ini.Get(ini, Section, "AOSource", "0"), 0);
                chkAo.Checked = aoSource != 0;
                SelectIndex(cmbAoMethod, aoSource >= 3 ? 2 : (aoSource == 2 ? 1 : 0));
                SelectIndex(cmbAoQuality, ToInt(Ini.Get(ini, Section, "AOQuality", "2"), 2));
                SetNum(numAoRadius, Ini.Get(ini, Section, "AORadius", "0.6"), 0.6m);
                SetNum(numAoStrength, Ini.Get(ini, Section, "AOStrength", "100"), 100m);
                SelectIndex(cmbAoTemporal, ToInt(Ini.Get(ini, Section, "AOTemporalFilter", "1"), 1));
                SelectIndex(cmbAoSkip, ToInt(Ini.Get(ini, Section, "AOSkipGamePasses", "1"), 1));
                SelectIndex(cmbAoBounce, ToInt(Ini.Get(ini, Section, "AOColorBounce", "0"), 0));
                SelectIndex(cmbDofMode, Math.Min(2, ToInt(Ini.Get(ini, Section, "DepthOfFieldMode", "1"), 1)));
                SelectIndex(cmbDofQuality, ToInt(Ini.Get(ini, Section, "DepthOfFieldQuality", "1"), 1));
                SetNum(numDofFocus, Ini.Get(ini, Section, "DepthOfFieldFocusDistance", "100"), 100m);
                SetNum(numDofBlur, Ini.Get(ini, Section, "DepthOfFieldBlurRadius", "100"), 100m);
                SetNum(numDofFar, Ini.Get(ini, Section, "DepthOfFieldFarStrength", "100"), 100m);
                SetNum(numDofTransition, Ini.Get(ini, Section, "DepthOfFieldVanillaTransition", "100"), 100m);
                Relayout();
                int sharp = ToInt(Ini.Get(ini, Section, "DLAASharpening", "0"), 0);
                numSharp.Value = Math.Max(0, Math.Min(100, sharp));
                LoadDisplay();
                LoadGameOptions();
            }
            finally
            {
                loading = was;
            }
            UpdateModified();
            PreselectSuggestedIfFresh();
        }

        // A fresh install (no DGI quality settings in ReShade.ini yet) shows the suggested preset in the Presets list;
        // it is applied only when the player clicks Apply (Dec 7 2026). Existing settings: the list is left alone.
        void PreselectSuggestedIfFresh()
        {
            if (cmbPreset == null || suggestedPreset < 0 || !IsGameFolder(txtFolder.Text)) return;
            if (Ini.Get(ReShadeIni, Section, "SSGIQuality", null) != null
                || Ini.Get(ReShadeIni, Section, "ResolutionScalePreset", null) != null) return;
            if (cmbPreset.SelectedIndex == suggestedPreset + 1) return;
            cmbPreset.SelectedIndex = suggestedPreset + 1;
            cmbPreset.Invalidate();
            UpdatePresetButtons();
        }

        // Dec 10 2026 review: a slider step only marks the settings to be saved; the save runs ~300 ms after the
        // last step, when the drag ends, or before anything else reads or writes ReShade.ini (FlushPendingSave).
        void QueueSettingSave()
        {
            UpdateModified();
            if (loading) return;
            if (!IsGameFolder(txtFolder.Text)) return;
            pendingSave = true;
            settingsSaveTimer.Stop();
            settingsSaveTimer.Start();
        }

        // Saves a waiting slider change now (nothing when none is waiting).
        void FlushPendingSave()
        {
            if (!pendingSave) return;
            pendingSave = false;
            if (settingsSaveTimer != null) settingsSaveTimer.Stop();
            OnSettingChanged();
        }

        void OnSettingChanged()
        {
            UpdateModified();
            if (loading) return;
            if (!IsGameFolder(txtFolder.Text)) return;
            // Dec 10 2026 review: this saves every setting, so a waiting slider save is covered too.
            pendingSave = false;
            if (settingsSaveTimer != null) settingsSaveTimer.Stop();
            // Dec 10 2026 review: never show the message box in the middle of a slider drag (it took the mouse-up,
            // so the slider kept following the mouse). The drag's end saves, and shows it then.
            if (NumBox.AnyDragging) { pendingSave = true; return; }
            // While the game runs, the mod writes all its values back to ReShade.ini whenever its
            // own menu changes, so a change saved here could be lost without a word (Dec 2 2026
            // code review). Same rule as the game's own options page.
            if (GameRunning())
            {
                MessageBox.Show(this, "Close the game first, then change these settings.", Text);
                LoadSettings();
                return;
            }
            try
            {
                string ini = ReShadeIni;
                // Collected first and written in one go: one ReShade.ini rewrite per change.
                List<string[]> values = CollectSettings();
                values.AddRange(CollectDisplay());
                Ini.SetMany(ini, Section, values);
                lastIniWrite = IniWriteTime();
                // Dec 8 2026 (code skim L8): launcher.ini apart, so a read-only launcher folder does not block the game
                // folder's settings or the ray-tracing add-on swap below.
                try { Ini.Set(configPath, "Launcher", "ScalePreset", cmbScale.SelectedIndex.ToString()); }
                catch (Exception) { }
                ShowSaved();
                // The Ray tracing switch picks which effects add-on is in the game folder.
                string syncError = SyncEffectsAddon();
                if (syncError.Length > 0 && syncError != lastSyncError)
                    MessageBox.Show(this, "Could not switch the mod's ray-tracing version in the game folder:\n" + syncError +
                        "\n\nThe launcher tries again when you click Launch.", Text);
                lastSyncError = syncError;
            }
            catch (UnauthorizedAccessException)
            {
                ReportAccessDenied();
            }
            catch (Exception ex)
            {
                MessageBox.Show(this, "Could not save the settings:\n" + ex.Message, Text);
            }
            RefreshStatus();
        }

        // ------------------------------------------------- the game's own graphics options
        // A row for one of the game's options (file and key null: the resolution row, which
        // writes two keys). Saved straight into the game's file when it changes.
        Choice AddGameOptionRow(string file, string key, string label, string[] items, string[] values, string tip,
            Func<bool> applies)
        {
            Panel panel = AddRow(label, false, applies);
            Choice c = new Choice();
            int segW;
            bool seg = Choice.ShouldSegment(items, Font, S(340), out segW);
            c.Setup(items, seg, segW);
            c.Height = S(30); c.Left = S(222); c.Top = S(2);
            if (!seg) c.Width = S(340);
            c.AccessibleName = label;
            c.SelectedIndexChanged += delegate { OnGameOptionChanged(); };
            panel.Controls.Add(c);
            tips.SetToolTip(c, tip);
            lastRow.Input = c; lastRow.Tip = tip;
            if (file != null)
            {
                GameOption o = new GameOption();
                o.File = file; o.Key = key; o.Values = values; o.Box = c;
                gameOptions.Add(o);
            }
            return c;
        }

        string GameFile(string name) { return Path.Combine(txtFolder.Text, name); }

        // The value of "KEY": in the game's JSON (a number, true or false), or null.
        static string JsonValue(string text, string key)
        {
            if (text == null) return null;
            Match m = Regex.Match(text, "\"" + Regex.Escape(key) + "\"\\s*:\\s*(true|false|[-+0-9.eE]+)");
            return m.Success ? m.Groups[1].Value : null;
        }

        static string JsonReplace(string text, string key, string value)
        {
            return Regex.Replace(text, "(\"" + Regex.Escape(key) + "\"\\s*:\\s*)(true|false|[-+0-9.eE]+)", "${1}" + value);
        }

        static bool SameJsonValue(string a, string b)
        {
            if (a == null || b == null) return false;
            if (string.Equals(a, b, StringComparison.OrdinalIgnoreCase)) return true;
            double x, y;
            return double.TryParse(a, System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out x)
                && double.TryParse(b, System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out y)
                && x == y;
        }

        static string ReadText(string path)
        {
            if (!File.Exists(path)) return null;
            using (FileStream fs = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete))
            using (StreamReader reader = new StreamReader(fs))
                return reader.ReadToEnd();
        }

        // Why the Game graphics page can't be changed right now ("" when it can).
        string GameOptionsNotice()
        {
            if (!IsGameFolder(txtFolder.Text)) return "";
            if (!File.Exists(GameFile(GraphicOptionsFile)))
                return "The game hasn't saved its options yet. Start the game once; then they can be changed here.";
            if (GameRunning()) return "The game is running. Close it to change these settings here.";
            return "";
        }

        // Reads the game's files into the Game graphics page. Rows are greyed out while the game
        // runs or its files are missing.
        void LoadGameOptions()
        {
            if (cmbGoResolution == null) return;
            bool was = loadingGameOptions;
            loadingGameOptions = true;
            try
            {
                bool folder = IsGameFolder(txtFolder.Text);
                string graphic = null, window = null;
                try
                {
                    if (folder)
                    {
                        graphic = ReadText(GameFile(GraphicOptionsFile));
                        window = ReadText(GameFile(WindowInfoFile));
                    }
                }
                catch (Exception) { }
                bool editable = graphic != null && !GameRunning();
                foreach (GameOption o in gameOptions)
                {
                    string value = JsonValue(o.File == WindowInfoFile ? window : graphic, o.Key);
                    int index = -1;
                    for (int i = 0; i < o.Values.Length; i++)
                        if (SameJsonValue(value, o.Values[i])) { index = i; break; }
                    o.Box.SelectedIndex = index;
                    o.Box.Enabled = editable && value != null;
                }
                // Full screen resolution: the monitor's modes, plus the game's current one.
                goResolutions = NativeScreen.Modes();
                int w = ToInt(JsonValue(graphic, "FULLSCREEN_RESOLUTION_WIDTH") ?? "0", 0);
                int h = ToInt(JsonValue(graphic, "FULLSCREEN_RESOLUTION_HEIGHT") ?? "0", 0);
                Size current = new Size(w, h);
                if (w > 0 && h > 0 && !goResolutions.Contains(current)) goResolutions.Insert(0, current);
                string[] names = new string[goResolutions.Count];
                for (int i = 0; i < names.Length; i++) names[i] = goResolutions[i].Width + " x " + goResolutions[i].Height;
                cmbGoResolution.Setup(names, false, 0);
                cmbGoResolution.Width = S(340);
                cmbGoResolution.SelectedIndex = goResolutions.IndexOf(current);
                cmbGoResolution.Enabled = editable && w > 0 && h > 0;
            }
            finally
            {
                loadingGameOptions = was;
            }
            Relayout();
        }

        void OnGameOptionChanged()
        {
            if (loading || loadingGameOptions) return;
            if (!IsGameFolder(txtFolder.Text)) return;
            if (GameRunning())
            {
                MessageBox.Show(this, "Close the game first, then change these settings.", Text);
                LoadGameOptions();
                return;
            }
            try
            {
                SaveGameOptions(GraphicOptionsFile);
                SaveGameOptions(WindowInfoFile);
                ShowSaved();
            }
            catch (UnauthorizedAccessException)
            {
                ReportAccessDenied();
            }
            catch (Exception ex)
            {
                MessageBox.Show(this, "Could not save the game's options:\n" + ex.Message, Text);
            }
            Relayout();
        }

        // Writes the page's choices into one of the game's files; only the values change.
        void SaveGameOptions(string name)
        {
            string path = GameFile(name);
            string text = ReadText(path);
            if (text == null) return;
            string updated = text;
            foreach (GameOption o in gameOptions)
            {
                if (o.File != name || o.Box.SelectedIndex < 0 || o.Box.SelectedIndex >= o.Values.Length) continue;
                if (JsonValue(updated, o.Key) == null) continue;
                updated = JsonReplace(updated, o.Key, o.Values[o.Box.SelectedIndex]);
            }
            if (name == GraphicOptionsFile && cmbGoResolution.SelectedIndex >= 0 && cmbGoResolution.SelectedIndex < goResolutions.Count)
            {
                Size s = goResolutions[cmbGoResolution.SelectedIndex];
                updated = JsonReplace(updated, "FULLSCREEN_RESOLUTION_WIDTH", s.Width.ToString(System.Globalization.CultureInfo.InvariantCulture));
                updated = JsonReplace(updated, "FULLSCREEN_RESOLUTION_HEIGHT", s.Height.ToString(System.Globalization.CultureInfo.InvariantCulture));
            }
            if (updated != text) Ini.SafeWriteAllText(path, updated);
        }

        // For "Copy diagnostics": the game's own options in one line.
        string GameOptionsSummary(string folder)
        {
            List<string> parts = new List<string>();
            try
            {
                string graphic = ReadText(Path.Combine(folder, GraphicOptionsFile));
                string window = ReadText(Path.Combine(folder, WindowInfoFile));
                if (graphic == null) return "not found";
                foreach (string key in new string[] { "FULLSCREEN_RESOLUTION_WIDTH", "FULLSCREEN_RESOLUTION_HEIGHT",
                    "RESOLUTION_SCALING", "FRAME_RATE_LIMIT", "VSYNC", "HDR", "CASSHARPEN", "TEXTURE_QUALITY", "TEXTURE_FILTERING",
                    "SHADOW_QUALITY", "MODEL_QUALITY", "MOTION_BLUR", "VOLUMETRIC_LIGHTING", "SCREEN_SPACE_REFLECTION",
                    "SUB_SURFACE_SCATTERING", "DEPTH_OF_FIELD", "AMBIENT_OCCLUSION", "BLOOM" })
                {
                    string v = JsonValue(graphic, key);
                    if (v != null) parts.Add(key + "=" + v);
                }
                string mode = JsonValue(window, "DISPLAY_MODE");
                if (mode != null) parts.Add("DISPLAY_MODE=" + mode);
            }
            catch (Exception ex)
            {
                return "could not read (" + ex.Message + ")";
            }
            return string.Join(" ", parts.ToArray());
        }

        // -------------------------------------------------------------- status
        static bool GameRunning()
        {
            // The Process objects hold handles; free them now instead of waiting for the garbage collector
            // (Dec 5 2026 code review).
            Process[] found = Process.GetProcessesByName("DetroitBecomeHuman");
            foreach (Process p in found) p.Dispose();
            return found.Length > 0;
        }

        ExeState GetExeState()
        {
            string exe = Path.Combine(txtFolder.Text, "DetroitBecomeHuman.exe");
            if (!File.Exists(exe)) return ExeState.Missing;
            try
            {
                ExeBuild build = ExeBuildOf(exe);
                if (build == null) return ExeState.Unsupported;
                byte[] code = ReadBytesAt(exe, build.OpcodeOffset, 8);
                if (code == null) return ExeState.Unsupported;
                for (int i = 0; i < 4; i++)
                    if (code[i] != Opcode[i]) return ExeState.Unsupported;
                if (Same(code, 4, build.LoweredDisplacement)) return ExeState.Patched;
                if (Same(code, 4, build.OriginalDisplacement)) return ExeState.Original;
                return ExeState.Unsupported;
            }
            catch (Exception)
            {
                return ExeState.Unsupported;
            }
        }

        static bool Same(byte[] data, int offset, byte[] expected)
        {
            for (int i = 0; i < expected.Length; i++)
                if (data[offset + i] != expected[i]) return false;
            return true;
        }

        // True when the two files have the same size and bytes, ignoring `skipLength` bytes at
        // `skipOffset` (0 = none). Compared 1 MB at a time.
        static bool SameFilesExcept(string a, string b, long skipOffset, int skipLength)
        {
            if (!File.Exists(a) || !File.Exists(b)) return false;
            if (new FileInfo(a).Length != new FileInfo(b).Length) return false;
            const int chunk = 1 << 20;
            byte[] x = new byte[chunk];
            byte[] y = new byte[chunk];
            using (FileStream fa = new FileStream(a, FileMode.Open, FileAccess.Read, FileShare.ReadWrite))
            using (FileStream fb = new FileStream(b, FileMode.Open, FileAccess.Read, FileShare.ReadWrite))
            {
                long position = 0;
                for (;;)
                {
                    int na = ReadFull(fa, x);
                    int nb = ReadFull(fb, y);
                    if (na != nb) return false;
                    if (na == 0) return true;
                    for (int i = 0; i < na; i++)
                    {
                        long at = position + i;
                        if (skipLength > 0 && at >= skipOffset && at < skipOffset + skipLength) continue;
                        if (x[i] != y[i]) return false;
                    }
                    position += na;
                }
            }
        }

        static int ReadFull(Stream s, byte[] buffer)
        {
            int total = 0;
            while (total < buffer.Length)
            {
                int n = s.Read(buffer, total, buffer.Length - total);
                if (n <= 0) break;
                total += n;
            }
            return total;
        }

        static bool SameFiles(string a, string b)
        {
            return SameFilesExcept(a, b, 0, 0);
        }

        // The `count` bytes of `path` at `offset`, or null.
        static byte[] ReadBytesAt(string path, long offset, int count)
        {
            try
            {
                using (FileStream fs = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite))
                {
                    if (fs.Length < offset + count) return null;
                    fs.Seek(offset, SeekOrigin.Begin);
                    byte[] data = new byte[count];
                    return ReadFull(fs, data) == count ? data : null;
                }
            }
            catch (Exception)
            {
                return null;
            }
        }

        // True when `backup` is the original of the patched `exe`: the same build, every byte equal
        // except the 4 the patch changes, and the original value there. A backup kept from an older
        // game version (Epic updated the game since) fails this, so it is never copied over a newer exe.
        static bool BackupMatchesPatchedExe(string exe, string backup)
        {
            if (!File.Exists(exe) || !File.Exists(backup)) return false;
            ExeBuild build = ExeBuildOf(exe);
            if (build == null) return false;
            byte[] a = ReadBytesAt(exe, build.OpcodeOffset, 8);
            byte[] b = ReadBytesAt(backup, build.OpcodeOffset, 8);
            if (a == null || b == null) return false;
            if (!Same(a, 0, Opcode) || !Same(b, 0, Opcode)) return false;
            if (!Same(a, 4, build.LoweredDisplacement) || !Same(b, 4, build.OriginalDisplacement)) return false;
            return SameFilesExcept(exe, backup, build.DisplacementOffset, 4);
        }

        // Puts the original exe back from DetroitBecomeHuman_orig.exe, but only when the backup is the
        // original of the exe that is there now. Returns one line for a message; `restored` says whether
        // the exe was replaced.
        string RestoreExeFromBackup(string exe, string backup, out bool restored)
        {
            restored = false;
            if (!File.Exists(backup))
                return "No exe backup (DetroitBecomeHuman_orig.exe) was found, so the exe was left as it is.";
            ExeState state = GetExeState();
            if (state == ExeState.Original)
                return "The game's exe is already the original, so it was left as it is.";
            if (state != ExeState.Patched || !BackupMatchesPatchedExe(exe, backup))
                return "The exe backup does not match this version of the game (the game was probably updated), so it was not used: " +
                       "it could break the game. To get the original exe back, use Verify in the Epic Games Launcher " +
                       "(Steam: Properties > Installed Files > Verify integrity of game files).";
            // Dec 10 2026 review: copied next to the exe first and then swapped in, so a failed or cut-off copy never
            // leaves a broken exe (File.Copy wrote over the exe directly).
            string temp = exe + ".dgi-tmp";
            try
            {
                File.Copy(backup, temp, true);
                if (!SameFiles(backup, temp)) throw new IOException("Copying the exe backup was incomplete.");
                File.Replace(temp, exe, null, true);
            }
            catch
            {
                try { if (File.Exists(temp)) File.Delete(temp); } catch (Exception) { }
                throw;
            }
            restored = true;
            return "The original exe was restored.";
        }

        void RefreshStatus()
        {
            string folder = txtFolder.Text;
            bool ok = IsGameFolder(folder);
            btnInstall.Enabled = btnPatch.Enabled = btnRestore.Enabled = btnLaunch.Enabled = ok;
            btnUninstall.Enabled = btnDiag.Enabled = ok;
            UpdatePresetButtons();
            if (!ok)
            {
                lblExe.Text = "Game not found. Click Browse and choose the folder with DetroitBecomeHuman.exe.";
                lblMod.Text = lblReShade.Text = lblDlss.Text = lblSession.Text = "";
                SetBanner("Game not found. Click Browse and choose the folder with DetroitBecomeHuman.exe.", Color.Firebrick);
                UpdateChips();
                Relayout();
                return;
            }

            ExeState state = GetExeState();
            switch (state)
            {
                case ExeState.Original:
                    lblExe.Text = "Game exe: original (resolution scale limited to 70%)"; break;
                case ExeState.Patched:
                    lblExe.Text = "Game exe: patched (resolution scale can go below 70%)"; break;
                case ExeState.Unsupported:
                    lblExe.Text = "Game exe: not a version this patch supports (Epic, or Steam Build 12158144; patch unavailable)"; break;
                default:
                    lblExe.Text = "Game exe: missing"; break;
            }
            btnPatch.Enabled = state == ExeState.Original;
            btnRestore.Enabled = File.Exists(Path.Combine(folder, "DetroitBecomeHuman_orig.exe")) && state == ExeState.Patched;

            int missing = 0, outdated = 0, disabled = 0;
            string modDir = Path.Combine(appDir, "mod");
            bool haveSource = Directory.Exists(modDir);
            foreach (string name in ModFiles)
            {
                string dst = Path.Combine(folder, name);
                if (!File.Exists(dst))
                {
                    if (File.Exists(dst + ".off")) disabled++; else missing++;
                    continue;
                }
                string src = Path.Combine(modDir, name);
                if (name == EffectsAddon)
                {
                    // Either build this launcher carries counts as up to date: the Ray tracing switch
                    // picks between them at the next setting change or Launch.
                    if (haveSource && File.Exists(src) && InstalledEffectsBuild(folder) == 0) outdated++;
                }
                else if (haveSource && File.Exists(src))
                {
                    FileInfo a = new FileInfo(src), b = new FileInfo(dst);
                    if (a.Length != b.Length || a.LastWriteTimeUtc != b.LastWriteTimeUtc) outdated++;
                }
            }
            bool testBuild = TestBuildInstalled(folder);
            if (testBuild) outdated = 0;   // the test build's add-ons differ from the launcher's on purpose
            modDisabled = disabled > 0;
            updatingMod = true;
            chkModEnabled.Checked = !modDisabled;
            updatingMod = false;
            if (modDisabled && missing == 0)
                lblMod.Text = "Mod files: installed but turned off (the game will run without the mod)";
            else if (missing > 0)
                lblMod.Text = "Mod files: " + missing + " of " + ModFiles.Length + " missing (click Install / update mod files)";
            else if (testBuild)
                lblMod.Text = "Mod files: TEST BUILD installed (testing tools, not for players; \"Install / update mod files\" puts the normal mod back)";
            else if (outdated > 0)
                lblMod.Text = "Mod files: installed, update available";
            else
                lblMod.Text = "Mod files: installed and up to date";
            btnInstall.Enabled = haveSource;

            bool haveReShade = Directory.Exists(Path.Combine(folder, "reshade-shaders"))
                || File.Exists(Path.Combine(folder, "ReShade.ini"))
                || File.Exists(Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.CommonApplicationData), @"ReShade\ReShade64.dll"));
            lblReShade.Text = haveReShade
                ? "ReShade: found"
                : "ReShade: not found - install ReShade 6.8+ with add-on support and choose Vulkan";
            if (!hasNvidia)
                lblDlss.Text = "GPU: no NVIDIA card found, so FSR is used (DLSS is not available)";
            else
                lblDlss.Text = File.Exists(Path.Combine(folder, "nvngx_dlss.dll"))
                    ? "nvngx_dlss.dll: found (DLSS available on NVIDIA GPUs)"
                    : "nvngx_dlss.dll: not in the game folder (only for DLSS; get it from bin\\x64 of NVIDIA's Streamline SDK)";
            UpdateSessionLine(folder);
            UpdateChips();

            string note = "";
            if (GameRunning()) note = "The game is running. Close it before changing settings or files.";
            else if (chkUpscale.Checked && cmbScale.SelectedIndex >= 2 && state != ExeState.Patched)
                note = "Resolution scales below 70% need the exe patch (use the button or leave auto-patch on).";
            lblNote.Text = note;

            UpdateBanner(state, missing, outdated, haveReShade, haveSource);
            Relayout();
        }

        void SetBanner(string text, Color color)
        {
            int tone = 0;   // information (accent colour)
            if (color == Color.SeaGreen) tone = 1;
            else if (color == Color.DarkOrange) tone = 2;
            else if (color == Color.Firebrick) tone = 3;
            banner.Tone = tone;
            banner.Text = text;
        }

        // The one line that says whether you can press Launch.
        void UpdateBanner(ExeState state, int missing, int outdated, bool haveReShade, bool haveSource)
        {
            bool lowScale = chkUpscale.Checked && cmbScale.SelectedIndex >= 2;
            if (GameRunning())
                SetBanner("The game is running. Close it before changing settings or files.", Color.SteelBlue);
            else if (modDisabled)
                SetBanner("The mod is turned off: the game will start without upscaling. Tick \"Mod enabled\" to turn it back on.", Color.SteelBlue);
            else if (missing > 0)
                SetBanner(haveSource
                    ? "Not ready: the mod files are not installed. Click \"Install / update mod files\"."
                    : "Not ready: the mod files are not installed and the launcher's mod folder is missing.", Color.Firebrick);
            else if (!haveReShade)
                SetBanner("Not ready: ReShade was not found in the game folder. Install ReShade 6.8+ with add-on support (Vulkan).", Color.Firebrick);
            else if (lowScale && state == ExeState.Unsupported)
                SetBanner("Almost ready: this preset needs the exe patch, which is unavailable for this exe. The game will use 70%.", Color.DarkOrange);
            else if (outdated > 0)
                SetBanner("Ready, but an updated mod build is available. Click \"Install / update mod files\".", Color.DarkOrange);
            else if (lowScale && state == ExeState.Original)
                SetBanner(chkAutoPatch.Checked
                    ? "Ready: the exe will be patched automatically when you launch."
                    : "Almost ready: this preset needs the exe patch. Click \"Patch exe\" or turn on automatic patching.",
                    chkAutoPatch.Checked ? Color.SeaGreen : Color.DarkOrange);
            else
                SetBanner("Ready to play.", Color.SeaGreen);
        }

        // ----------------------------------------------- GPU, log, elevation
        static List<string> GetGpuNames()
        {
            List<string> names = new List<string>();
            try
            {
                using (RegistryKey key = Registry.LocalMachine.OpenSubKey(
                    @"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"))
                {
                    if (key == null) return names;
                    foreach (string name in key.GetSubKeyNames())
                    {
                        using (RegistryKey sub = key.OpenSubKey(name))
                        {
                            if (sub == null) continue;
                            string desc = sub.GetValue("DriverDesc") as string;
                            if (desc != null && !names.Contains(desc)) names.Add(desc);
                        }
                    }
                }
            }
            catch (Exception) { }
            return names;
        }

        static bool HasNvidiaGpu()
        {
            List<string> names = GetGpuNames();
            if (names.Count == 0) return true;
            foreach (string name in names)
                if (name.IndexOf("NVIDIA", StringComparison.OrdinalIgnoreCase) >= 0) return true;
            return false;
        }

        // The graphics card with the most video memory (the game's card on PCs with integrated graphics too), from the
        // display drivers' registry keys: HardwareInformation.qwMemorySize (64-bit, newer drivers) or .MemorySize
        // (32-bit, may be binary). 0 bytes when unknown.
        static long GetGpuMemory(out string gpuName)
        {
            gpuName = "";
            long best = 0;
            try
            {
                using (RegistryKey key = Registry.LocalMachine.OpenSubKey(
                    @"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"))
                {
                    if (key == null) return 0;
                    foreach (string name in key.GetSubKeyNames())
                    {
                        try
                        {
                            using (RegistryKey sub = key.OpenSubKey(name))
                            {
                                if (sub == null) continue;
                                long bytes = RegistryNumber(sub.GetValue("HardwareInformation.qwMemorySize"));
                                if (bytes <= 0) bytes = RegistryNumber(sub.GetValue("HardwareInformation.MemorySize"));
                                if (bytes <= best) continue;
                                best = bytes;
                                gpuName = (sub.GetValue("DriverDesc") as string) ?? "";
                            }
                        }
                        catch (Exception) { }   // "Properties" and other keys a user may not open
                    }
                }
            }
            catch (Exception) { }
            return best;
        }

        static long RegistryNumber(object value)
        {
            if (value is long) return (long)value;
            if (value is int) return (long)(uint)(int)value;
            byte[] b = value as byte[];
            if (b == null) return 0;
            if (b.Length >= 8) return BitConverter.ToInt64(b, 0);
            if (b.Length >= 4) return (long)BitConverter.ToUInt32(b, 0);
            return 0;
        }

        // The strongest cards, which get Max (the author's rules, Dec 7 2026). "RX 7900 XT" also matches the XTX.
        static readonly string[] MaxPresetGpus = { "RTX 4080", "RTX 4090", "RTX 5080", "RTX 5090", "RX 7900 XT", "RX 9070 XT" };

        // The built-in preset for this PC (index into PresetStore.BuiltInNames: 0 Quality, 1 Balanced, 2 Performance,
        // 3 Max), or -1 when the video memory is unknown. Rules (the author, Dec 7 2026): under 6 GB Performance, 6-8 GB
        // Balanced, 10 GB or more Quality; Max only for MaxPresetGpus; a 4K screen one step lower.
        static int SuggestPreset(out string why)
        {
            string gpu;
            long bytes = GetGpuMemory(out gpu);
            if (bytes <= 0)
            {
                why = "the graphics card's video memory could not be read";
                return -1;
            }
            double gb = bytes / (1024.0 * 1024.0 * 1024.0);
            Size screen = NativeScreen.Primary();
            bool is4k;
            int preset = PresetForPc(gb, gpu, screen, out is4k);
            why = (gpu.Length > 0 ? gpu + ", " : "") + Math.Round(gb) + " GB, " + screen.Width + "x" + screen.Height +
                  (is4k ? ", one step lower for 4K" : "");
            return preset;
        }

        // The rules alone (testable): video memory in GB, the card's name, the screen in pixels.
        static int PresetForPc(double gb, string gpu, Size screen, out bool is4k)
        {
            // Steps from strongest: 0 Max, 1 Quality, 2 Balanced, 3 Performance.
            int step = gb < 5.5 ? 3 : gb < 9.5 ? 2 : 1;
            if (step == 1 && gb >= 11.5)
                foreach (string m in MaxPresetGpus)
                    if (gpu.IndexOf(m, StringComparison.OrdinalIgnoreCase) >= 0) { step = 0; break; }
            is4k = (long)screen.Width * screen.Height >= 3840L * 2160L * 95 / 100;
            if (is4k && step < 3) step++;
            switch (step)
            {
                case 0: return 3;   // Max
                case 1: return 0;   // Quality
                case 2: return 1;   // Balanced
                default: return 2;  // Performance
            }
        }

        static bool IsAdmin()
        {
            try
            {
                using (WindowsIdentity id = WindowsIdentity.GetCurrent())
                    return new WindowsPrincipal(id).IsInRole(WindowsBuiltInRole.Administrator);
            }
            catch (Exception) { return false; }
        }

        void ReportAccessDenied()
        {
            if (IsAdmin())
            {
                MessageBox.Show(this,
                    "Windows still blocked writing to the game folder, even as administrator. Check that the folder or the file is not read-only.",
                    Text);
                return;
            }
            DialogResult answer = MessageBox.Show(this,
                "Windows blocked writing to the game folder.\n\nRestart the launcher as administrator now?",
                Text, MessageBoxButtons.YesNo);
            if (answer != DialogResult.Yes) return;
            try
            {
                ProcessStartInfo info = new ProcessStartInfo(Application.ExecutablePath);
                info.UseShellExecute = true;
                info.Verb = "runas";
                Process.Start(info);
                Application.Exit();
            }
            catch (Exception)
            {
                // The user declined the Windows prompt: stay open as before.
            }
        }

        void UpdateSessionLine(string folder)
        {
            string path = Path.Combine(folder, "ReShade.log");
            if (!File.Exists(path))
            {
                lblSession.Text = "Last session: no ReShade.log yet (start the game once)";
                lastLogKey = "";
                return;
            }
            try
            {
                FileInfo info = new FileInfo(path);
                string key = path + "|" + info.LastWriteTimeUtc.Ticks + "|" + info.Length;
                if (key == lastLogKey) return;
                // Dec 10 2026 review: only the last 256 KB is read first (the log can be a few MB and this ran at every
                // focus change); the whole log only when that part has no upscaler line.
                const int tailBytes = 256 * 1024;
                string pattern = @"created upscaler (.+?) render=(\d+)x(\d+) output=(\d+)x(\d+)";
                MatchCollection found = null;
                if (info.Length > tailBytes)
                {
                    found = Regex.Matches(Encoding.UTF8.GetString(ReadShared(path, info.Length - tailBytes, tailBytes)), pattern);
                    if (found.Count == 0) found = null;
                }
                if (found == null)
                {
                    string text;
                    using (FileStream fs = new FileStream(path, FileMode.Open, FileAccess.Read,
                        FileShare.ReadWrite | FileShare.Delete))
                    using (StreamReader reader = new StreamReader(fs))
                        text = reader.ReadToEnd();
                    found = Regex.Matches(text, pattern);
                }
                if (found.Count == 0)
                {
                    lblSession.Text = "Last session: no FSR upscaler recorded (DLSS, native TAA, or the mod did not load)";
                }
                else
                {
                    Match m = found[found.Count - 1];
                    double ratio = double.Parse(m.Groups[4].Value) / Math.Max(1.0, double.Parse(m.Groups[2].Value));
                    lblSession.Text = "Last session: " + m.Groups[1].Value + " " +
                        m.Groups[2].Value + "x" + m.Groups[3].Value + " -> " +
                        m.Groups[4].Value + "x" + m.Groups[5].Value + " (" +
                        ratio.ToString("0.0", System.Globalization.CultureInfo.InvariantCulture) + "x upscale)";
                }
                lastLogKey = key;
            }
            catch (Exception)
            {
                lblSession.Text = "Last session: ReShade.log is in use (close the game to read it)";
                lastLogKey = "";
            }
        }

        void ResetDefaults()
        {
            if (!IsGameFolder(txtFolder.Text)) return;
            Ask("Put every mod setting back to its default?", "Reset all", ResetDefaultsNow);
        }

        void ResetDefaultsNow()
        {
            if (!IsGameFolder(txtFolder.Text)) return;
            loading = true;
            ResetControlsToDefaults();
            ResetDisplayControls();
            loading = false;
            Relayout();
            OnSettingChanged();
            // The Vanilla switch and the debug views have no controls here, so "Reset all" sets them
            // directly: the mod on, every debug view off (Dec 2 2026 code review).
            if (GameRunning()) return;
            try
            {
                Ini.SetMany(ReShadeIni, Section, new List<string[]> {
                    new string[] { "ModEffects", "1" },
                    new string[] { "BloomDebugView", "0" },
                    new string[] { "SSGIDebugView", "0" },
                    new string[] { "ContactShadowsDebugView", "0" },
                    new string[] { "AODebugView", "0" },
                    new string[] { "SSSRDenoiseDebug", "0" },
                    new string[] { "SSSRDebugView", "0" },
                    new string[] { "CubemapOcclusionDebugView", "0" },
                    new string[] { "RenderDebugMode", "0" },
                    new string[] { "RenderDebugDashboard", "0" },
                    new string[] { "RtPocShadowView", "0" },
                    new string[] { "RtPocAoView", "0" },
                    new string[] { "RtPocGiView", "0" },
                    new string[] { "LookLightLevelView", "0" },
                });
            }
            catch (Exception ex)
            {
                MessageBox.Show(this, "Could not reset the debug views:\n" + ex.Message, Text);
            }
        }

        // The defaults live in the page reset functions, so "Reset all", the Default preset
        // and the per-setting reset marks always agree with the page Reset buttons.
        void ResetControlsToDefaults()
        {
            ResetUpscaleControls();
            ResetGiControls();
            ResetSssrControls();
            ResetAoControls();
            ResetDofControls();
        }

        // Removes every saved RenoDX preset section from ReShade.ini. The rest of ReShade.ini
        // (effects, keys, other add-ons) is not touched, and ReShade.ini.bak keeps the old file.
        void ClearSavedSettings()
        {
            if (!IsGameFolder(txtFolder.Text)) return;
            if (!EnsureGameClosed()) return;
            Ask("Delete all saved RenoDX settings, including HDR? A backup is saved as ReShade.ini.bak.", "Delete", ClearSavedNow);
        }

        void ClearSavedNow()
        {
            if (!IsGameFolder(txtFolder.Text)) return;
            if (!EnsureGameClosed()) return;
            try
            {
                string ini = ReShadeIni;
                if (!File.Exists(ini))
                {
                    MessageBox.Show(this, "There is no ReShade.ini in the game folder yet, so nothing to clear.", Text);
                    return;
                }
                // Dec 10 2026 review: a waiting slider save would write the old values back after the clear.
                pendingSave = false;
                settingsSaveTimer.Stop();
                // Dec 10 2026 review: the backup is made only when something will be removed. Before, every click
                // replaced ReShade.ini.bak, so a second click lost the backup of the settings cleared by the first.
                if (IniClear.HasSection(ini, "renodx-preset")) File.Copy(ini, ini + ".bak", true);
                int removed = IniClear.RemoveSections(ini, "renodx-preset");
                loading = true;
                ResetControlsToDefaults();
                ResetDisplayControls();
                loading = false;
                Relayout();
                MessageBox.Show(this,
                    removed > 0
                        ? "Cleared " + removed + " saved preset section(s). Start the game to use fresh defaults."
                        : "No saved RenoDX presets were found in ReShade.ini.", Text);
            }
            catch (Exception ex)
            {
                loading = false;
                MessageBox.Show(this, "Could not clear the settings: " + ex.Message, Text);
            }
        }

        // ------------------------------------------------------------- actions
        bool EnsureGameClosed()
        {
            if (!GameRunning()) return true;
            MessageBox.Show(this, "Close the game first.", Text);
            return false;
        }

        void InstallMod()
        {
            if (!EnsureGameClosed()) return;
            string modDir = Path.Combine(appDir, "mod");
            List<string> staged = new List<string>();
            try
            {
                // Copy every file next to its target first (name + ".new") and check its size. Only when
                // all of them copied are the old files replaced, so a failed copy never leaves half an install.
                foreach (string name in ModFiles)
                {
                    // The effects add-on comes from mod\rt while the Ray tracing switch is on.
                    string src = ModSource(name);
                    if (!File.Exists(src))
                        throw new FileNotFoundException("Missing from the launcher's mod folder: " + src.Substring(modDir.Length).TrimStart('\\'));
                    string tmp = Path.Combine(txtFolder.Text, name + ".new");
                    staged.Add(tmp);
                    File.Copy(src, tmp, true);
                    if (new FileInfo(tmp).Length != new FileInfo(src).Length)
                        throw new IOException("Copying " + name + " into the game folder was incomplete.");
                }
                // Dec 10 2026 (release skim item 12): all or nothing. Each replace keeps the old file as ".dgi-prev";
                // if any swap fails (a locked file midway), every file already swapped gets its old version back,
                // so the game folder never ends with new and old add-ons mixed. The backups go once all swapped.
                List<KeyValuePair<string, string>> swapped = new List<KeyValuePair<string, string>>();
                try
                {
                    foreach (string name in ModFiles)
                    {
                        string dest = Path.Combine(txtFolder.Text, name);
                        string tmp = dest + ".new";
                        string prev = dest + ".dgi-prev";
                        if (File.Exists(prev)) File.Delete(prev);
                        if (File.Exists(dest)) { File.Replace(tmp, dest, prev); swapped.Add(new KeyValuePair<string, string>(dest, prev)); }
                        else { File.Move(tmp, dest); swapped.Add(new KeyValuePair<string, string>(dest, null)); }
                        staged.Remove(tmp);
                    }
                }
                catch (Exception)
                {
                    for (int k = swapped.Count - 1; k >= 0; k--)
                    {
                        try
                        {
                            if (swapped[k].Value != null) File.Replace(swapped[k].Value, swapped[k].Key, null);
                            else File.Delete(swapped[k].Key);
                        }
                        catch (Exception) { }
                    }
                    throw;
                }
                foreach (KeyValuePair<string, string> s in swapped)
                {
                    if (s.Value != null) { try { File.Delete(s.Value); } catch (Exception) { } }
                    string off = s.Key + ".off";
                    if (File.Exists(off)) File.Delete(off);
                }
                string marker = Path.Combine(txtFolder.Text, TestBuildMarker);
                if (File.Exists(marker)) File.Delete(marker);   // a test build was replaced by the normal mod
                string extra = "";
                if (GetExeState() == ExeState.Original && chkAutoPatch.Checked)
                {
                    extra = PatchExe()
                        ? "\n\nThe game exe was patched so the lower resolution presets work."
                        : "\n\nThe exe could not be patched; presets below Native AA will use 70%.";
                }
                MessageBox.Show(this,
                    "Mod files installed." + extra + "\n\nIf this is the first time, start the game once, quit, and start it again.",
                    Text);
            }
            catch (UnauthorizedAccessException)
            {
                ReportAccessDenied();
            }
            catch (Exception ex)
            {
                MessageBox.Show(this, "Install failed:\n" + ex.Message, Text);
            }
            finally
            {
                // Copies left from a failed install (the installed files themselves were not touched).
                foreach (string tmp in staged)
                {
                    try { if (File.Exists(tmp)) File.Delete(tmp); }
                    catch (Exception) { }
                }
            }
            RefreshStatus();
        }

        bool PatchExe()
        {
            if (!EnsureGameClosed()) return false;
            string exe = Path.Combine(txtFolder.Text, "DetroitBecomeHuman.exe");
            string backup = Path.Combine(txtFolder.Text, "DetroitBecomeHuman_orig.exe");
            ExeState state = GetExeState();
            if (state == ExeState.Patched) return true;
            if (state != ExeState.Original)
            {
                MessageBox.Show(this, "This exe is not a version the patch supports (Epic, or Steam Build 12158144), so nothing was changed.", Text);
                return false;
            }
            ExeBuild build = ExeBuildOf(exe);
            if (build == null) return false;
            try
            {
                // The backup is this exe as it is now (the original). One left from an older game version
                // is replaced, so a later restore never puts an outdated exe back.
                if (!SameFiles(exe, backup)) File.Copy(exe, backup, true);
                using (FileStream fs = new FileStream(exe, FileMode.Open, FileAccess.ReadWrite, FileShare.Read))
                {
                    fs.Seek(build.DisplacementOffset, SeekOrigin.Begin);
                    fs.Write(build.LoweredDisplacement, 0, build.LoweredDisplacement.Length);
                }
            }
            catch (UnauthorizedAccessException)
            {
                ReportAccessDenied();
                return false;
            }
            catch (Exception ex)
            {
                MessageBox.Show(this, "Patch failed:\n" + ex.Message, Text);
                return false;
            }
            RefreshStatus();
            return GetExeState() == ExeState.Patched;
        }

        void RestoreExe()
        {
            if (!EnsureGameClosed()) return;
            string exe = Path.Combine(txtFolder.Text, "DetroitBecomeHuman.exe");
            string backup = Path.Combine(txtFolder.Text, "DetroitBecomeHuman_orig.exe");
            try
            {
                bool restored;
                MessageBox.Show(this, RestoreExeFromBackup(exe, backup, out restored), Text);
            }
            catch (UnauthorizedAccessException)
            {
                ReportAccessDenied();
            }
            catch (Exception ex)
            {
                MessageBox.Show(this, "Restore failed:\n" + ex.Message, Text);
            }
            RefreshStatus();
        }

        void UninstallMod()
        {
            if (!EnsureGameClosed()) return;
            string folder = txtFolder.Text;
            string exe = Path.Combine(folder, "DetroitBecomeHuman.exe");
            string backup = Path.Combine(folder, "DetroitBecomeHuman_orig.exe");
            if (MessageBox.Show(this,
                "Remove the mod files from the game folder and restore the original exe?\n\nReShade itself and your ReShade.ini are not touched.",
                Text, MessageBoxButtons.YesNo) != DialogResult.Yes) return;
            List<string> removed = new List<string>();
            try
            {
                foreach (string name in ModFiles)
                {
                    string path = Path.Combine(folder, name);
                    if (File.Exists(path + ".off")) File.Delete(path + ".off");
                    if (!File.Exists(path)) continue;
                    File.Delete(path);
                    removed.Add(name);
                }
                if (File.Exists(Path.Combine(folder, TestBuildMarker))) File.Delete(Path.Combine(folder, TestBuildMarker));
                // Dec 8 2026 (code skim L2): the plain game must not keep a low render scale from an upscaling preset
                // (as Mod off does).
                string json = Path.Combine(folder, "GraphicOptions.JSON");
                if (File.Exists(json))
                {
                    string text = File.ReadAllText(json);
                    string fixedText = Regex.Replace(text, "(\"RESOLUTION_SCALING\"\\s*:\\s*)[-+0-9.eE]+", "${1}1.0");
                    if (fixedText != text) Ini.SafeWriteAllText(json, fixedText);
                }
                bool restored;
                string exeText = RestoreExeFromBackup(exe, backup, out restored);
                // Dec 10 2026 review: the launcher's own leftovers go too. The exe backup only once the exe is
                // checked to be the original (restored now, or already); a backup that did not match is kept.
                if (File.Exists(backup) && GetExeState() == ExeState.Original)
                {
                    File.Delete(backup);
                    removed.Add("DetroitBecomeHuman_orig.exe");
                }
                List<string> leftovers = new List<string>();
                foreach (string name in new string[] { "ReShade.ini", GraphicOptionsFile, WindowInfoFile })
                {
                    leftovers.Add(name + ".dgi-bak");   // the previous version kept by Ini.SafeWrite*
                    leftovers.Add(name + ".dgi-tmp");   // a write that was cut off
                }
                leftovers.Add("DetroitBecomeHuman.exe.dgi-tmp");
                foreach (string name in ModFiles) leftovers.Add(name + ".new");   // a cut-off install or add-on swap
                foreach (string name in leftovers)
                {
                    string path = Path.Combine(folder, name);
                    try
                    {
                        if (!File.Exists(path)) continue;
                        File.Delete(path);
                        removed.Add(name);
                    }
                    catch (Exception) { }   // a leftover that can't be removed doesn't stop the uninstall
                }
                MessageBox.Show(this, removed.Count + " mod file(s) removed.\n" + exeText, Text);
            }
            catch (UnauthorizedAccessException)
            {
                ReportAccessDenied();
            }
            catch (Exception ex)
            {
                MessageBox.Show(this, "Uninstall failed:\n" + ex.Message, Text);
            }
            lastLogKey = "";
            RefreshStatus();
        }

        // Collects what is needed for a bug report and puts it on the clipboard.
        void CopyDiagnostics()
        {
            try
            {
                Clipboard.SetText(BuildDiagnosticsText(txtFolder.Text));
                MessageBox.Show(this, "The diagnostics were copied to the clipboard. Paste them into your bug report.", Text);
            }
            catch (Exception ex)
            {
                MessageBox.Show(this, "Could not collect the diagnostics:\n" + ex.Message, Text);
            }
        }

        // The text of "Copy diagnostics" (also diagnostics.txt in the bug report zip).
        string BuildDiagnosticsText(string folder)
        {
            StringBuilder sb = new StringBuilder();
            {
                sb.AppendLine("Detroit DGI Launcher " + Assembly.GetExecutingAssembly().GetName().Version);
                sb.AppendLine("Windows: " + Environment.OSVersion.VersionString);
                sb.AppendLine("GPU: " + string.Join(", ", GetGpuNames().ToArray()));
                {
                    string sugWhy;
                    int sug = SuggestPreset(out sugWhy);
                    sb.AppendLine("Suggested preset: " + (sug >= 0 ? PresetStore.BuiltInNames[sug] : "none") + " (" + sugWhy + ")");
                }
                sb.AppendLine("Game folder: " + folder);
                AppendDiagnosticExtras(sb);
                string exe = Path.Combine(folder, "DetroitBecomeHuman.exe");
                long size = File.Exists(exe) ? new FileInfo(exe).Length : -1L;
                ExeBuild exeBuild = ExeBuildOf(exe);
                sb.AppendLine("Exe: " + size + " bytes (" + (exeBuild != null ? exeBuild.Name + " build" : "unknown build") +
                              "), patch state " + GetExeState());
                foreach (string name in ModFiles)
                {
                    string path = Path.Combine(folder, name);
                    sb.AppendLine("Mod file " + name + ": " +
                        (File.Exists(path) ? new FileInfo(path).Length + " bytes" : "missing"));
                }
                int build = InstalledEffectsBuild(folder);
                sb.AppendLine("Effects add-on in the game folder: " +
                    (build == 3 ? "TEST BUILD (dgi-test-build.txt)" : build == 2 ? "ray-tracing build" : build == 1 ? "normal build" : build == 0 ? "another (older) build" : "none (missing or turned off)") +
                    "; launcher's ray-tracing build " + (File.Exists(RtAddonSource()) ? "present" : "missing"));
                sb.AppendLine("reshade-shaders folder: " + (Directory.Exists(Path.Combine(folder, "reshade-shaders")) ? "yes" : "no"));
                sb.AppendLine("nvngx_dlss.dll: " + (File.Exists(Path.Combine(folder, "nvngx_dlss.dll")) ? "yes" : "no"));
                sb.AppendLine(FrameGenerationDll + ": " + (File.Exists(Path.Combine(folder, FrameGenerationDll)) ? "yes" : "no"));
                string nvidiaMissing = MissingNvidiaFrameGenerationDlls(folder);
                sb.AppendLine("NVIDIA Streamline files (DLSS frame generation): " + (nvidiaMissing.Length == 0 ? "all present" : "missing " + nvidiaMissing));
                sb.AppendLine("MFGUnlocker.dll (multi frame generation, Dec 13 2026): " + (File.Exists(Path.Combine(folder, "MFGUnlocker.dll")) ? "yes" : "no"));
                sb.AppendLine("Game options: " + GameOptionsSummary(folder));
                sb.AppendLine();
                sb.AppendLine("[" + Section + "]");
                string[] keys = new string[] { "UpscalerBackend", "DLSSMode", "ResolutionScalePreset", "DLAASharpening",
                    "UncapFps", "FrameLimit", "FrameLimitFps", "FrameLimitBackground", "FrameGeneration", "FrameGenerationMultiplier", "MfgUnlocker", "SSGIEnabled", "SSGIQuality", "SSGIResolution", "SSGIMethod", "SSGINormals", "SSGIIntensity", "SSGISecondBounce", "SSGIFadeDistance", "SSGIBounceLimit", "SSGIRadius", "SSGIThickness", "SSGIAmbientOcclusion", "SSGITemporalSmoothing", "DenoiseMode", "SSGIDenoiser", "ContactShadows", "ContactShadowsStrength", "ContactShadowsLength", "SkinDetail", "SkinSoftness", "SkinShine", "SkinQuality", "SkinColorBleed", "UltraShadows", "UltraModelDetail", "UltraTextureMemory", "UltraVolumetrics", "SSSREnabled", "SSSRRays", "SSSRIntensity", "SSSRThickness", "SSSRIterations", "SSSRReflectUnflagged", "SSSRUnflaggedRays", "SSSRDenoiser", "CubemapOcclusion", "CubemapOcclusionStrength", "CubemapOcclusionRadius", "CubemapContactHardening", "CubemapContactHardeningStrength", "SSSRDenoiseStability", "SSSRDenoiseSharpness", "SSSRCache", "SSSRCacheUnflagged", "SSSRCacheQuality", "SSSRCacheIntensity", "SSSRCacheSharp", "SSSRCacheLookups", "SSSRSplit", "CompareShotKey", "SSSRCacheLayers", "SSSRCacheLifetime", "SSSRCacheMaxAge", "AOSource", "AOQuality", "AORadius", "AOStrength", "FSRJitterMode", "FSRJitterCancel", "FSRVersion", "DLSSPreset", "DLSSJitterMode", "DLSSMVJittered", "AspectRatioMode", "DepthOfFieldMode", "OutputMode", "ToneMapTypeV2", "PeakBrightnessSource", "ToneMapPeakNits", "ToneMapGameNits", "ToneMapUINits", "CASMode", "CASStrength", "ColorGradeExposure", "ColorGradeHighlights", "ColorGradeShadows", "ColorGradeContrast", "ColorGradeSaturation", "SceneGradeStrength", "FilmGrain", "BloomStrength", "BloomThreshold", "BloomSize",
                    // The Vanilla switch and the debug views: a left-on one looks like a broken mod (Dec 2 2026 code review).
                    "ContactShadowsFlickerFilter", "ModToggleKey", "SSGIGameAlbedo",
                    "JitterPattern", "TextureSharpness", "FSRBrightPixelStability", "FSRThinObjectStability", "WetSurfaceMask",
                    "ContactShadowsLamps", "ContactShadowsBeforeGlass", "SSSRRoughnessShortcuts", "SSSREarlyExit", "AOTemporalFilter", "AOSkipGamePasses", "AOColorBounce",
                    "MotionBlurShutter", "MotionBlurQuality", "EvenMotionBlur", "LookFilmPrint", "LookNatural", "LookNightVision", "LookHalation",
                    // Ray tracing (experimental).
                    "RayTracing", "RtPoc", "RtPocView", "RtPocRays", "RtPocSpecOcc", "RtPocDenoise", "RtPocGhosts", "RtPocMemory", "RtPocUnflagged", "RtPocAim",
                    "RtPocShadows", "RtPocAo", "RtPocGi", "RtPocGiRays", "RtPocAlbedo", "RtPocGiDenoise", "RtToggleKey", "RtPocLabel",
                    "RtPocShadowMap", "RtPocMaterialsLive", "RtPocLampViews", "RtPocWiderCulling", "RtPocShine", "RtPocSunSoft", "RtPocGlass",
                    "RtPocShadowView", "RtPocAoView", "RtPocGiView", "LookLightLevelView",
                    "ModEffects", "BloomDebugView", "SSGIDebugView", "ContactShadowsDebugView", "AODebugView", "SSSRDenoiseDebug", "SSSRDebugView", "CubemapOcclusionDebugView", "RenderDebugMode", "RenderDebugDashboard" };
                foreach (string key in keys)
                    sb.AppendLine(key + "=" + Ini.Get(ReShadeIni, Section, key, "(not set)"));
                sb.AppendLine();

                string logPath = Path.Combine(folder, "ReShade.log");
                if (!File.Exists(logPath))
                {
                    sb.AppendLine("ReShade.log: not found");
                }
                else
                {
                    string text;
                    using (FileStream fs = new FileStream(logPath, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete))
                    using (StreamReader reader = new StreamReader(fs))
                        text = reader.ReadToEnd();
                    string[] patterns = new string[] { "Initializing crosire", "Detroit upscaler", "Detroit ultrawide",
                        "created upscaler", "available upscaler versions", "pinning FSR", "Detroit FSR: GPU",
                        "Detroit resolution scale", "render preset", "Detroit DOF:",
                        // Frame generation: setup, problems and crashes only (not the 10 s summaries).
                        "Detroit FG: running below", "Detroit FG: AMD runtime", "frame generation context created",
                        "frame generation is off", "frame generation off after", "GPU crash (device lost)",
                        // NVIDIA DLSS frame generation (Streamline): setup and problems only.
                        "NVIDIA DLSS: Streamline started", "NVIDIA DLSS: GPU ", "supported on this GPU",
                        "device handed to Streamline", "NVIDIA DLSS: after attaching", "NVIDIA DLSS: DLSS-G status",
                        "NVIDIA DLSS stays off", "stays off for this session", "calls to Streamline stop",
                        "frame generation pauses", "trying frame generation again",
                        // Ray tracing: whether the device got it, and the scene setup.
                        "device created with ray tracing", "device created WITHOUT ray tracing", "reflections: scene ready" };
                    List<string> picked = new List<string>();
                    int rejected = 0;
                    foreach (string line in text.Split('\n'))
                    {
                        if (line.IndexOf("frame rejected safely", StringComparison.Ordinal) >= 0) rejected++;
                        foreach (string pattern in patterns)
                        {
                            if (line.IndexOf(pattern, StringComparison.Ordinal) < 0) continue;
                            string trimmed = line.TrimEnd('\r');
                            if (trimmed.Length > 260) trimmed = trimmed.Substring(0, 260);
                            picked.Add(trimmed);
                            break;
                        }
                    }
                    sb.AppendLine("ReShade.log (key lines, " + rejected + " rejected frame(s)):");
                    int start = Math.Max(0, picked.Count - 40);
                    for (int i = start; i < picked.Count; i++) sb.AppendLine(picked[i]);
                }
            }
            return sb.ToString();
        }

        // "Make bug report": one zip on the desktop with the diagnostics, ReShade.log, the settings files and
        // recent crash dumps, so a player can attach a single file to a Nexus or GitHub report. Nothing is sent.
        const long BugReportLogLimit = 8L * 1024 * 1024;     // a longer ReShade.log keeps its start and its end
        const long BugReportDumpLimit = 64L * 1024 * 1024;   // bigger dumps (full memory dumps) are left out
        const int BugReportMaxDumps = 5;
        const int BugReportDumpDays = 3;

        bool bugReportBusy;

        void MakeBugReport()
        {
            string folder = txtFolder.Text;
            if (!IsGameFolder(folder))
            {
                MessageBox.Show(this, "Choose the game folder first (Game page).", Text);
                return;
            }
            if (bugReportBusy) return;
            string zipPath = "";
            string diag;
            try
            {
                string desktop = Environment.GetFolderPath(Environment.SpecialFolder.DesktopDirectory);
                if (string.IsNullOrEmpty(desktop) || !Directory.Exists(desktop)) desktop = appDir;
                zipPath = Path.Combine(desktop, "DGI bug report " + DateTime.Now.ToString("yyyy-MM-dd HHmm") + ".zip");
                for (int n = 2; File.Exists(zipPath); n++)
                    zipPath = Path.Combine(desktop, "DGI bug report " + DateTime.Now.ToString("yyyy-MM-dd HHmm") + " (" + n + ").zip");
                // The diagnostics read the controls, so they are collected here, on the window's thread.
                try { diag = BuildDiagnosticsText(folder); }
                catch (Exception ex) { diag = "Could not collect the diagnostics: " + ex.Message + "\r\n"; }
            }
            catch (Exception ex)
            {
                MessageBox.Show(this, "Could not make the bug report:\n" + ex.Message, Text);
                return;
            }

            // Dec 10 2026 review: the zip is written on a background thread (crash dumps can be tens of MB, and the
            // window froze meanwhile); the button is greyed out until it is done.
            bugReportBusy = true;
            if (btnBugReport != null) { btnBugReport.Enabled = false; btnBugReport.Text = "Making bug report..."; }
            string config = configPath;
            string target = zipPath;
            System.Threading.Thread worker = new System.Threading.Thread(delegate()
            {
                string error = null;
                bool denied = false;
                long size = 0;
                int dumpCount = 0;
                try
                {
                    StringBuilder notes = new StringBuilder();
                    List<FileInfo> dumps = RecentCrashDumps(folder, notes);
                    dumpCount = dumps.Count;
                    using (SimpleZip zip = new SimpleZip(target))
                    {
                        zip.Add("diagnostics.txt", Encoding.UTF8.GetBytes(
                            diag + "\r\nBug report made " + DateTime.Now.ToString("yyyy-MM-dd HH:mm:ss") +
                            (GameRunning() ? " (the game was running)" : "") + "\r\n" + notes.ToString()), DateTime.Now);
                        AddLogToZip(zip, Path.Combine(folder, "ReShade.log"));
                        foreach (string name in new string[] { "ReShade.ini", GraphicOptionsFile, WindowInfoFile })
                            AddFileToZip(zip, Path.Combine(folder, name), "settings/" + name);
                        AddFileToZip(zip, config, "settings/launcher.ini");
                        foreach (FileInfo d in dumps)
                            AddFileToZip(zip, d.FullName, "crash dumps/" + d.Name);
                    }
                    size = new FileInfo(target).Length;
                }
                catch (UnauthorizedAccessException)
                {
                    denied = true;
                }
                catch (Exception ex)
                {
                    error = ex.Message;
                }
                if (denied || error != null)
                {
                    try { if (File.Exists(target)) File.Delete(target); } catch { }
                }
                try
                {
                    BeginInvoke((MethodInvoker)delegate
                    {
                        bugReportBusy = false;
                        if (btnBugReport != null) { btnBugReport.Enabled = true; btnBugReport.Text = "Make bug report"; }
                        if (denied)
                        {
                            MessageBox.Show(this, "Could not write the bug report to " + target + " (access denied).", Text);
                            return;
                        }
                        if (error != null)
                        {
                            MessageBox.Show(this, "Could not make the bug report:\n" + error, Text);
                            return;
                        }
                        try { Process.Start("explorer.exe", "/select,\"" + target + "\""); } catch { }
                        MessageBox.Show(this,
                            "Bug report saved on your desktop:\n" + Path.GetFileName(target) + " (" + (size + 1023) / 1024 + " KB, " +
                            dumpCount + " crash dump(s)).\n\n" +
                            "Attach this file to your bug report and say what you did when the problem happened.\n" +
                            "It holds the mod's log, your mod and game settings and recent crash files. File paths in it can show your Windows user name.",
                            Text);
                    });
                }
                catch (Exception) { }   // the window was closed meanwhile
            });
            worker.IsBackground = true;
            worker.Start();
        }

        // Crash dumps of the game from the last few days: Detroit's own (GUID-named .dmp in the game folder) and
        // Windows' (LocalAppData\CrashDumps). Newest first; very large ones are listed in the notes, not added.
        List<FileInfo> RecentCrashDumps(string folder, StringBuilder notes)
        {
            List<FileInfo> all = new List<FileInfo>();
            DateTime since = DateTime.Now.AddDays(-BugReportDumpDays);
            List<string> places = new List<string>();
            places.Add(folder);
            string local = Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData);
            if (!string.IsNullOrEmpty(local)) places.Add(Path.Combine(local, "CrashDumps"));
            foreach (string place in places)
            {
                try
                {
                    if (!Directory.Exists(place)) continue;
                    foreach (string f in Directory.GetFiles(place, "*.dmp", SearchOption.TopDirectoryOnly))
                    {
                        FileInfo fi = new FileInfo(f);
                        if (fi.LastWriteTime < since) continue;
                        // Windows' folder holds dumps of every program: only the game's.
                        if (place != folder && fi.Name.IndexOf("DetroitBecomeHuman", StringComparison.OrdinalIgnoreCase) < 0) continue;
                        all.Add(fi);
                    }
                }
                catch (Exception ex)
                {
                    notes.AppendLine("Crash dumps in " + place + ": could not list (" + ex.Message + ")");
                }
            }
            all.Sort(delegate(FileInfo a, FileInfo b) { return b.LastWriteTime.CompareTo(a.LastWriteTime); });
            List<FileInfo> picked = new List<FileInfo>();
            notes.AppendLine("Crash dumps from the last " + BugReportDumpDays + " days: " + all.Count);
            foreach (FileInfo fi in all)
            {
                string line = "  " + fi.FullName + "  " + fi.LastWriteTime.ToString("yyyy-MM-dd HH:mm:ss") + "  " + fi.Length / 1024 + " KB";
                if (fi.Length > BugReportDumpLimit) line += "  (too large, not added)";
                else if (picked.Count >= BugReportMaxDumps) line += "  (older, not added)";
                else picked.Add(fi);
                notes.AppendLine(line);
            }
            return picked;
        }

        static byte[] ReadShared(string path, long offset, int count)
        {
            using (FileStream fs = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete))
            {
                fs.Seek(offset, SeekOrigin.Begin);
                byte[] data = new byte[count];
                int got = 0;
                while (got < count)
                {
                    int r = fs.Read(data, got, count - got);
                    if (r <= 0) break;
                    got += r;
                }
                if (got < count) Array.Resize(ref data, got);
                return data;
            }
        }

        static void AddFileToZip(SimpleZip zip, string path, string name)
        {
            if (string.IsNullOrEmpty(path) || !File.Exists(path)) return;
            FileInfo fi = new FileInfo(path);
            // Dec 10 2026 review: streamed into the zip, not read into memory whole.
            zip.AddStreamed(name, fi.LastWriteTime, delegate(Stream to) { CopyShared(path, 0, fi.Length, to); });
        }

        // Copies `count` bytes of `path` from `offset` into `to`, 1 MB at a time (fewer if the file is shorter).
        static void CopyShared(string path, long offset, long count, Stream to)
        {
            using (FileStream fs = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete))
            {
                fs.Seek(offset, SeekOrigin.Begin);
                byte[] buffer = new byte[1 << 20];
                while (count > 0)
                {
                    int r = fs.Read(buffer, 0, (int)Math.Min(buffer.Length, count));
                    if (r <= 0) break;
                    to.Write(buffer, 0, r);
                    count -= r;
                }
            }
        }

        // ReShade.log can reach a few MB in a long session; past the limit keep its first 512 KB (the setup lines)
        // and its last part (where the problem usually is).
        static void AddLogToZip(SimpleZip zip, string path)
        {
            if (!File.Exists(path)) return;
            FileInfo fi = new FileInfo(path);
            if (fi.Length <= BugReportLogLimit)
            {
                AddFileToZip(zip, path, "ReShade.log");
                return;
            }
            const int head = 512 * 1024;
            int tail = (int)(BugReportLogLimit - head);
            byte[] gap = Encoding.UTF8.GetBytes("\r\n\r\n... (" + (fi.Length - head - tail) / 1024 + " KB of the log left out by the launcher) ...\r\n\r\n");
            // Dec 10 2026 review: streamed (start, note, end) instead of joined in memory.
            zip.AddStreamed("ReShade.log", fi.LastWriteTime, delegate(Stream to)
            {
                CopyShared(path, 0, head, to);
                to.Write(gap, 0, gap.Length);
                CopyShared(path, fi.Length - tail, tail, to);
            });
        }

        void LaunchGame()
        {
            if (!IsGameFolder(txtFolder.Text)) return;
            if (GameRunning())
            {
                MessageBox.Show(this, "The game is already running.", Text);
                return;
            }
            OnSettingChanged();   // saves, and puts the effects add-on the Ray tracing switch wants in place

            if (!modDisabled)
            {
                int have = InstalledEffectsBuild(txtFolder.Text);
                if (RtWanted() && have >= 0 && have != 2 && have != 3)
                {
                    string why = have == 0
                        ? "the mod files in the game folder are older than this launcher. Click \"Install / update mod files\" (Game page) first."
                        : !File.Exists(RtAddonSource())
                            ? "the ray-tracing version of the mod is missing from the launcher's mod\\rt folder. Unzip the whole DGI download again."
                            : "the ray-tracing version of the mod could not be put into the game folder" + (lastSyncError.Length > 0 ? " (" + lastSyncError + ")." : ".");
                    if (MessageBox.Show(this, "Ray tracing is on, but it can't start: " + why + "\n\nStart the game without ray tracing?",
                            Text, MessageBoxButtons.YesNo) != DialogResult.Yes) return;
                }
                else if (!RtWanted() && have == 2)
                {
                    MessageBox.Show(this, "Ray tracing is off, but the normal version of the mod could not be put back into the game folder" +
                        (lastSyncError.Length > 0 ? " (" + lastSyncError + ")" : "") +
                        ". The game starts with the ray-tracing version, with ray tracing off.", Text);
                }
            }

            // Dec 10 2026 review: the exe is patched only when the settings need it (upscaling on with a render scale
            // below the game's 70% minimum, the same rule as the status banner). Automatic patching used to patch it at
            // every launch even then; now it only skips the question.
            bool patchNeeded = chkUpscale.Checked && cmbScale.SelectedIndex >= 2;
            if (patchNeeded && GetExeState() == ExeState.Original)
            {
                bool doPatch = chkAutoPatch.Checked;
                if (!doPatch)
                {
                    doPatch = MessageBox.Show(this,
                        "The selected resolution scale is below the game's 70% minimum and the exe is not patched, so the game would use 70%.\n\nPatch the exe now?",
                        Text, MessageBoxButtons.YesNo) == DialogResult.Yes;
                }
                // Dec 8 2026 (code skim L7): a failed patch stops the launch (the patch is needed here).
                if (doPatch && !PatchExe()) return;
            }

            try
            {
                if (chkEpic.Checked && epicAppName.Length > 0)
                {
                    ProcessStartInfo epic = new ProcessStartInfo(
                        "com.epicgames.launcher://apps/" + epicAppName + "?action=launch&silent=true");
                    epic.UseShellExecute = true;
                    Process.Start(epic);
                }
                else
                {
                    ProcessStartInfo direct = new ProcessStartInfo(Path.Combine(txtFolder.Text, "DetroitBecomeHuman.exe"));
                    direct.WorkingDirectory = txtFolder.Text;
                    direct.UseShellExecute = true;
                    Process.Start(direct);
                }
                // The game start has been handed off: close the launcher so it
                // cannot hold the game back. A failed start (catch below) leaves
                // the window open so the error stays readable.
                Close();
            }
            catch (Exception ex)
            {
                MessageBox.Show(this, "Could not start the game:\n" + ex.Message, Text);
            }
        }

        void OpenPath(string path)
        {
            try
            {
                if (File.Exists(path) || Directory.Exists(path)) Process.Start(path);
                else MessageBox.Show(this, "Not found: " + path, Text);
            }
            catch (Exception ex)
            {
                MessageBox.Show(this, ex.Message, Text);
            }
        }
    }
}
