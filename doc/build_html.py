#!/usr/bin/env python3
"""
Convert every .md file in the doc/ tree to a styled .html counterpart.
Run from the repo root or from doc/:
    python3 doc/build_html.py
"""

import os
import subprocess
import re
from pathlib import Path

SCRIPT_DIR = Path(__file__).parent.resolve()

CSS = """
<style>
:root {
  --bg:      #0f1117;
  --surface: #1a1d27;
  --border:  #2a2d3a;
  --text:    #e2e4ed;
  --muted:   #6b7280;
  --accent:  #818cf8;
  --green:   #22c55e;
  --yellow:  #eab308;
  --blue:    #60a5fa;
  --code-bg: #13151f;
}
* { box-sizing: border-box; margin: 0; padding: 0; }
html { scroll-behavior: smooth; }
body {
  background: var(--bg);
  color: var(--text);
  font-family: 'SF Mono', 'Cascadia Code', 'Fira Code', monospace;
  font-size: 14px;
  line-height: 1.75;
  padding: 0;
}
.topbar {
  background: var(--surface);
  border-bottom: 1px solid var(--border);
  padding: 10px 40px;
  display: flex;
  align-items: center;
  gap: 16px;
  font-size: 12px;
  position: sticky;
  top: 0;
  z-index: 10;
}
.topbar a { color: var(--accent); text-decoration: none; }
.topbar a:hover { text-decoration: underline; }
.topbar .sep { color: var(--border); }
.topbar .md-link { color: var(--muted); margin-left: auto; }
.content {
  max-width: 860px;
  margin: 0 auto;
  padding: 48px 24px 80px;
}
h1 { font-size: 1.8rem; color: var(--text); margin-bottom: 8px; letter-spacing: -0.5px; }
h2 { font-size: 1.2rem; color: var(--text); margin: 40px 0 12px; padding-bottom: 6px;
     border-bottom: 1px solid var(--border); }
h3 { font-size: 1rem; color: var(--accent); margin: 28px 0 10px; }
h4 { font-size: 0.9rem; color: var(--muted); margin: 20px 0 8px; text-transform: uppercase; letter-spacing: 1px; }
p { margin: 10px 0; color: var(--text); }
a { color: var(--accent); text-decoration: none; }
a:hover { text-decoration: underline; }
code {
  background: var(--code-bg);
  border: 1px solid var(--border);
  border-radius: 4px;
  padding: 1px 6px;
  font-size: 13px;
  color: #a5b4fc;
}
pre {
  background: var(--code-bg);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 20px;
  margin: 16px 0;
  overflow-x: auto;
  line-height: 1.6;
}
pre code {
  background: none;
  border: none;
  padding: 0;
  font-size: 13px;
  color: #c4cde8;
}
table {
  width: 100%;
  border-collapse: collapse;
  margin: 16px 0;
  font-size: 13px;
}
th {
  background: var(--surface);
  color: var(--muted);
  text-align: left;
  padding: 8px 12px;
  border: 1px solid var(--border);
  text-transform: uppercase;
  font-size: 11px;
  letter-spacing: 0.5px;
}
td {
  padding: 8px 12px;
  border: 1px solid var(--border);
  color: var(--text);
  vertical-align: top;
}
tr:nth-child(even) td { background: #12141e; }
ul, ol { padding-left: 24px; margin: 8px 0; }
li { margin: 4px 0; }
li input[type=checkbox] { margin-right: 6px; accent-color: var(--accent); }
blockquote {
  border-left: 3px solid var(--accent);
  padding: 8px 16px;
  margin: 16px 0;
  color: var(--muted);
  background: var(--surface);
  border-radius: 0 6px 6px 0;
}
hr { border: none; border-top: 1px solid var(--border); margin: 32px 0; }
strong { color: var(--text); }
em { color: var(--muted); }
.status-complete { color: #22c55e; }
.status-next     { color: #60a5fa; }
.status-planned  { color: #6b7280; }
</style>
"""

TEMPLATE = """\
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>{title}</title>
{css}
</head>
<body>
<div class="topbar">
  <a href="{hub_rel}">↖ Grand Roadmap</a>
  {phase_link}
  <span class="sep">|</span>
  <span style="color:var(--muted)">{title}</span>
  <a class="md-link" href="{md_name}" title="View markdown source">source .md</a>
</div>
<div class="content">
{body}
</div>
</body>
</html>
"""

def md_to_html_body(md_path: Path) -> str:
    result = subprocess.run(
        ["pandoc", "--from=gfm", "--to=html", str(md_path)],
        capture_output=True, text=True, check=True
    )
    return result.stdout

def relative_hub(html_path: Path) -> str:
    return os.path.relpath(SCRIPT_DIR / "grand_roadmap.html", html_path.parent)

def phase_link_html(html_path: Path) -> str:
    # If inside a phase subdir, link to its OVERVIEW.html
    rel = html_path.relative_to(SCRIPT_DIR)
    parts = rel.parts
    if len(parts) >= 2:
        phase_dir = parts[0]
        overview = SCRIPT_DIR / phase_dir / "OVERVIEW.html"
        if html_path.name != "OVERVIEW.html" and overview.exists():
            return f'<span class="sep">|</span> <a href="OVERVIEW.html">↖ {phase_dir}</a>'
        elif html_path.name != "OVERVIEW.html":
            return f'<span class="sep">|</span> <span style="color:var(--muted)">{phase_dir}</span>'
    return ""

def title_from_md(md_path: Path) -> str:
    text = md_path.read_text()
    m = re.match(r"^#\s+(.+)", text, re.MULTILINE)
    return m.group(1).strip() if m else md_path.stem

def convert(md_path: Path) -> None:
    body = md_to_html_body(md_path)
    title = title_from_md(md_path)
    hub_rel = relative_hub(md_path.with_suffix(".html"))
    # Phase link is built after all OVERVIEWs exist; use placeholder path
    # (called after all files written, so OVERVIEW.html exists)
    phase_link = ""
    rel = md_path.relative_to(SCRIPT_DIR)
    parts = rel.parts
    if len(parts) >= 2 and md_path.name != "OVERVIEW.md":
        phase_link = f'<span class="sep">|</span> <a href="OVERVIEW.html">↖ {parts[0]}</a>'

    html = TEMPLATE.format(
        title=title,
        css=CSS,
        hub_rel=hub_rel,
        phase_link=phase_link,
        md_name=md_path.name,
        body=body,
    )
    out = md_path.with_suffix(".html")
    out.write_text(html)
    print(f"  {out.relative_to(SCRIPT_DIR)}")

def main():
    md_files = sorted(SCRIPT_DIR.rglob("*.md"))
    # Exclude build script itself (it's .py) and the legacy v0 roadmap if desired
    skip = set()
    print(f"Converting {len(md_files)} markdown files...")
    for md in md_files:
        if md.name in skip:
            continue
        try:
            convert(md)
        except subprocess.CalledProcessError as e:
            print(f"  ERROR {md.name}: {e.stderr[:200]}")
    print("Done.")

if __name__ == "__main__":
    main()
