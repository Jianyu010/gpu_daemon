"""Apply a trusted source ZIP while preserving mtimes of unchanged files."""
import argparse
from pathlib import Path
from zipfile import ZipFile

p=argparse.ArgumentParser(description=__doc__)
p.add_argument("archive",type=Path)
p.add_argument("destination",type=Path)
a=p.parse_args()
root=a.destination.resolve()
changed=[]
with ZipFile(a.archive) as archive:
    for entry in archive.infolist():
        if entry.is_dir():continue
        target=(root/entry.filename).resolve()
        if not target.is_relative_to(root):raise ValueError("archive path leaves destination")
        data=archive.read(entry)
        if target.is_file() and target.read_bytes()==data:continue
        target.parent.mkdir(parents=True,exist_ok=True)
        target.write_bytes(data)
        changed.append(entry.filename)
print("updated",len(changed),"files",changed)
