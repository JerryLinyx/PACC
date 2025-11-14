from pathlib import Path

def list_traces(root):
    print(f"== Listing traces under {root} ==")
    root = Path(root)

    for sub in sorted(root.glob("*")):
        if not sub.is_dir(): 
            continue

        print(f"\n[{sub.name}]")

        for p in sub.glob("power_*.csv"):
            print(" -", p.name, f"({p.stat().st_size} bytes)")

        for j in sub.rglob("*.json"):
            print(" -", j.relative_to(sub))
