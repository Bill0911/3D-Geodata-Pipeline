import pypdf
import sys, io, os
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

base = r'C:\Users\dober\Desktop\geodata pipeline\3D-Geodata-Pipeline\approach_materials\air-above voxel probing'
out_dir = r'C:\Users\dober\Desktop\geodata pipeline\3D-Geodata-Pipeline\approach_materials\extracted'
os.makedirs(out_dir, exist_ok=True)

papers = [
    'isprs-annals-V-4-2022-121-2022.pdf',
    'automatic indoor reconstruction version 2.pdf',
    'automatic indoor reconstruction from Point Clouds.pdf',
    'reconstruction of three-dimentional (3D).pdf',
    'pointcloud processing.pdf',
]
for p in papers:
    src = os.path.join(base, p)
    dst = os.path.join(out_dir, p.replace('.pdf', '.txt'))
    try:
        reader = pypdf.PdfReader(src)
        with open(dst, 'w', encoding='utf-8') as f:
            f.write(f'### FILE: {p}\n')
            f.write(f'### PAGES: {len(reader.pages)}\n\n')
            for i, page in enumerate(reader.pages):
                f.write(f'=== PAGE {i+1} ===\n')
                try:
                    f.write(page.extract_text() or '')
                except Exception as e:
                    f.write(f'[extract error: {e}]')
                f.write('\n\n')
        print('OK', p, 'pages=', len(reader.pages))
    except Exception as e:
        print('FAIL', p, e)
