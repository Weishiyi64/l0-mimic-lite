"""Compose matched previous/current videos and validate every decoded frame."""
import json,subprocess,sys
from pathlib import Path
import imageio.v2 as imageio
import imageio_ffmpeg
from PIL import Image,ImageDraw,ImageFont
root=Path('/experiment')
out=root/'videos/vs_previous'
out.mkdir(exist_ok=True)
ff=imageio_ffmpeg.get_ffmpeg_exe()
motions=sys.argv[1:] or ['yoga','chars']
report=[]
for motion in motions:
    expected={'yoga':624,'chars':977}[motion]
    for label,run in [('com2','owgh5nsc'),('com0','oyj5okc9')]:
        left=root/f'videos/previous_stage3_{motion}.mp4'
        right=root/f'videos/{label}_{motion}.mp4'
        for p in [left,right]:
            with imageio.get_reader(str(p)) as reader:
                meta=reader.get_meta_data(); count=reader.count_frames()
            assert count==expected and meta['fps']==50 and meta['size']==(1280,720),(p,count,meta)
        header=Image.new('RGB',(2560,48),'#18202b')
        draw=ImageDraw.Draw(header)
        try: font=ImageFont.truetype('DejaVuSans.ttf',25)
        except OSError:
            try: font=ImageFont.load_default(size=25)
            except TypeError: font=ImageFont.load_default()
        draw.text((20,8),f'LEFT: Previous Stage3 giafcizf / 500 | {motion}',fill='white',font=font)
        draw.text((1300,8),f'RIGHT: {run} / 500 | single_support_com = {2 if label=="com2" else 0}.0',fill='white',font=font)
        header_path=out/f'header_{label}_{motion}.png'; header.save(header_path)
        dest=out/f'{motion}_previous_left_{label}_right.mp4'
        graph='[0:v][1:v]hstack=inputs=2[body];[body]pad=2560:768:0:48[padded];[padded][2:v]overlay=0:0[v]'
        subprocess.run([ff,'-v','error','-y','-i',str(left),'-i',str(right),'-i',str(header_path),'-filter_complex',graph,
            '-map','[v]','-c:v','libx264','-crf','19','-preset','fast','-pix_fmt','yuv420p',str(dest)],check=True)
        subprocess.run([ff,'-v','error','-i',str(dest),'-f','null','-'],check=True)
        with imageio.get_reader(str(dest)) as reader:
            meta=reader.get_meta_data(); count=reader.count_frames()
        assert count==expected and meta['fps']==50 and meta['size']==(2560,768),(dest,count,meta)
        report.append(dict(file=dest.name,left_checkpoint='giafcizf/500',right_checkpoint=run+'/500',motion=motion,
            frames=count,fps=50,resolution=meta['size'],duration=meta['duration'],full_decode='passed'))
(out/('validation_'+'_'.join(motions)+'.json')).write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
