# Docker verification on 6 laptops

Milestone 3 requires that the Docker container works on the laptops of the 3 members of our group
and of the 3 members of the group assigned to us. Each person follows **only** the Quick start of the README:

```bash
git clone https://github.com/MarcoGiulioGrilli/TrashSort.git      # or Code → Download ZIP
cd TrashSort
docker build -t trashsort:1.0 .
docker run --rm -p 8000:8000 trashsort:1.0
```

## Checklist (≈ 5 minutes per laptop)
1. The build finishes without errors.
2. The terminal shows `Model 1.0 loaded` and `Uvicorn running on http://0.0.0.0:8000`.
3. http://localhost:8000 opens and the six test photos are visible.
4. The **glass** test photo (2nd) → *Green igloo* (confidence ≥ 60%).
5. A photo of your own (e.g. from the web or the phone) → an answer or "We're not sure".
6. *Was this right?* → *No, it's something else* → choose a material → "Thanks, your answer was saved."
7. http://localhost:8000/admin, token `trashsort-admin` → statistics show the requests and the feedback.

## Results

| # | Group | Person | Laptop / OS | CPU | Docker version | Build time | Steps 1–7 OK | Date | Notes  |
|---|---|---|---|---|---|---|---|---|---|
| 1 | TrashSort | Marco Giulio Grilli | MacBook Pro, macOS | Apple M1 Pro (arm64) | Docker Desktop | 14 s* | ✅ | 13-Dec-2026 | *after the base image download; avg. inference 33 ms |
| 2 | TrashSort | Carolina Garza Bravo | ThinkPad, Windows | Intel Core i7 | Docker Desktop | 24* | ✅ | 15-Dec | *after the base image download |
| 3 | TrashSort | Daniel Alfredo Aucatoma Guaman | HP Laptop, Ubuntu | Intel Core i5 x86_64| Docker Desktop| 1min 30s*| ✅| 14-Dec-2026| *build time affected by base image download, inference took 5.8ms |
| 4 | Assigned group | | | | | | | | |
| 5 | Assigned group | | | | | | | | |
| 6 | Assigned group | | | | | | | | |

Useful commands to fill the table: `docker --version`; on macOS  > About This Mac; on Windows Settings → System → About.
