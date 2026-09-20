import json,subprocess
from pathlib import Path
import imageio.v2 as imageio
import imageio_ffmpeg
from PIL import Image,ImageDraw,ImageFont
root=Path('/experiment/sim2sim_three'); ff=imageio_ffmpeg.get_ffmpeg_exe()
labels=['original','footfix','nocom']; report=[]
titles=['Original: 38m458kh / 750','Foot height fix: giafcizf / 500','No CoM reward: oyj5okc9 / 500']
for motion,expected in [('yoga',624),('chars',977)]:
    paths=[root/f'{label}_{motion}_ref.mp4' for label in labels]
    for p in paths:
        with imageio.get_reader(str(p)) as r:
            assert r.count_frames()==expected,(p,r.count_frames())
            assert r.get_meta_data()['fps']==50
    header=Image.new('RGB',(3840,80),'#18202b'); draw=ImageDraw.Draw(header)
    try: font=ImageFont.truetype('DejaVuSans.ttf',27)
    except OSError: font=ImageFont.load_default(size=27)
    for i,title in enumerate(titles):
        draw.text((i*1280+24,8),title+' | '+motion,fill='white',font=font)
        draw.text((i*1280+24,43),'Solid: simulated robot | Cyan: Blender reference',fill='#71cfff',font=font)
    hp=root/f'{motion}_header.png'; header.save(hp)
    dest=root/f'{motion}_three_stages_sim2sim_ref.mp4'
    cmd=[ff,'-v','error','-y']
    for p in paths+[hp]: cmd+=['-i',str(p)]
    cmd+=['-filter_complex','[0:v][1:v][2:v]hstack=inputs=3[b];[b]pad=3840:800:0:80[p];[p][3:v]overlay=0:0[v]','-map','[v]','-c:v','libx264','-preset','fast','-crf','19','-pix_fmt','yuv420p',str(dest)]
    subprocess.run(cmd,check=True)
    subprocess.run([ff,'-v','error','-i',str(dest),'-f','null','-'],check=True)
    with imageio.get_reader(str(dest)) as r:
        meta=r.get_meta_data(); count=r.count_frames()
        assert count==expected and meta['size']==(3840,800) and meta['fps']==50
        imageio.imwrite(root/f'{motion}_preview.png',r.get_data(expected//2))
    report.append(dict(file=dest.name,frames=count,fps=50,size=meta['size'],duration=meta['duration'],full_decode='passed',models=titles))
(root/'video_validation.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
