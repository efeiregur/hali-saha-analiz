"""Broadcast synchronized clips, with a separate table for direct observations."""
import csv
import json

import cv2
import numpy as np

from .dual import DT, analyse, closest
from .dual_source import OUTPUT, START, END, FPS, read_image
from .overlay import text, AA, WHITE, INK, DIM, BG, EDGE
from .video import VideoWriter

RED, BLUE = (55,56,196), (180,90,18)
GREEN, GOLD = (75,108,16), (45,211,255)
COLORS = [RED]*7 + [BLUE]*7


def clock(seconds):
    value = int(seconds+1e-6)
    return f'{value//60:02}:{value%60:02}'


def stats(tracks,balls):
    # Count the cameras that actually support each shared ID. A short single
    # view may never see all 14 players at once and cannot seed its own team.
    counts = np.array([[sum(p is not None and cam in p.sources for p in row)
                        for cam in (1,2)] + [sum(p is not None for p in row)]
                       for row in tracks])
    summary = {}
    for i,name in enumerate(('cam1','cam2','dual')):
        summary[name] = dict(mean=round(float(counts[:,i].mean()),3),
                             exactly14=int(sum(counts[:,i]==14)),
                             ball_samples=sum(p is not None for p in balls[i]))
    return counts,summary


def board(summary,total,start=START,end=END):
    im = np.full((1080,1920,3),BG,np.uint8)
    def label(value,x,y,size=22,color=INK,bold=False,anchor='left'):
        text(im,value,x,y,size,color,bold,anchor)
    cv2.rectangle(im,(0,0),(1920,75),INK,-1)
    label("HALI SAHA",26,38,34,WHITE,True)
    label("ÇİFT KAMERA",247,38,25,(157,232,180),True)
    label(f"{clock(start)}   —   {clock(end)}",886,38,26,WHITE,True)
    label("V4 + Ball V2   /   7 × 7",1420,38,22,WHITE,True)
    cv2.rectangle(im,(884,94),(1472,1048),WHITE,-1)
    label("Ortak saha",912,123,26,INK,True)
    label("TAKTİK GÖRÜNÜM",1445,123,17,DIM,True,'right')
    x,y,w,h = 914,171,528,820
    cv2.rectangle(im,(x-18,y-18),(x+w+18,y+h+18),(53,91,33),-1)
    for i in range(10):
        cv2.rectangle(im,(x,y+i*82),(x+w,y+(i+1)*82),[(68,111,47),(76,120,53)][i%2],-1)
    line = (176,212,162)
    cv2.rectangle(im,(x,y),(x+w,y+h),line,2,AA)
    cv2.line(im,(x,y+h//2),(x+w,y+h//2),line,2,AA)
    cv2.circle(im,(1178,581),63,line,2,AA)
    cv2.circle(im,(1178,581),4,line,-1,AA)
    for edge,s in [(y,1),(y+h,-1)]:
        cv2.rectangle(im,(1046,edge),(1310,edge+s*135),line,2,AA)
        cv2.rectangle(im,(1125,edge),(1231,edge-s*12),line,2,AA)
        cv2.circle(im,(1178,edge+s*96),3,line,-1,AA)
    label("Mavi",912,1029,19,BLUE,True)
    label("Kırmızı",989,1029,19,RED,True)
    label("1  Kaleci    /    2–7  Sanal numara",1445,1029,17,DIM,False,'right')
    cv2.rectangle(im,(1494,94),(1894,1048),WHITE,-1)
    for yy in [342,540,778]:
        cv2.line(im,(1518,yy),(1870,yy),EDGE,2)
    label("Anlık takip",1518,129,28,INK,True)
    label("İki açıda da",1518,210)
    label("Yalnız kamera 1",1518,252)
    label("Yalnız kamera 2",1518,294)
    label("Top takibi",1518,384,26,INK,True)
    label("Sarı halka top adayını gösterir.",1518,496,19,DIM)
    label(f"{end-start:g} saniyenin özeti",1518,585,26,INK,True)
    label("Ort. oyuncu",1745,635,17,DIM,False,'right')
    label("Top adayı",1868,635,17,DIM,False,'right')
    for i,(name,data) in enumerate(summary.items()):
        yy = 673+i*38
        color = GREEN if i==2 else INK
        label(['Kamera 1','Kamera 2','Birlikte'][i],1518,yy,21,color,i==2)
        label(f"{data['mean']:.2f}".replace('.',','),1745,yy,21,color,True,'right')
        label(f"%{100*data['ball_samples']/total:.1f}".replace('.',','),1868,yy,21,color,True,'right')
    label("14 oyuncu izlenen anlar",1518,819,23,INK,True)
    for i,data in enumerate(summary.values()):
        yy = 864+i*40
        color = GREEN if i==2 else DIM
        label(['K1','K2','Çift'][i],1518,yy,19,color,True)
        cv2.rectangle(im,(1576,yy-6),(1800,yy+6),BG,-1)
        cv2.rectangle(im,(1576,yy-6),(1576+round(224*data['exactly14']/total),yy+6),color,-1)
        label(data['exactly14'],1868,yy,20,color,True,'right')
    label(f"{total} ölçüm   /   160 ms aralık",1518,991,18,DIM)
    label("Sayılar doğruluk puanı değildir.",1518,1020,18,DIM)
    return im


def interpolate(t, times, array, gap, smooth=False):
    # Small gaps are drawn only in the video. The measurement tables stay untouched.
    from scipy.ndimage import gaussian_filter1d
    out = np.full((len(t),*array.shape[1:]),np.nan)
    for slot in range(array.shape[1]):
        idx = np.flatnonzero(np.isfinite(array[:,slot,0]))
        for part in np.split(idx,np.flatnonzero(np.diff(idx)>gap)+1):
            if not len(part):
                continue
            values = array[part,slot]
            if smooth:
                values = gaussian_filter1d(values,.95,axis=0,mode='nearest')
            # A source timestamp can differ from the nominal half-step by a few ms.
            mask = (t>=times[part[0]]-DT/2-.005) & (t<times[part[-1]]+DT/2+.005)
            for axis in range(array.shape[2]):
                out[mask,slot,axis] = np.interp(t[mask],times[part],values[:,axis])
    return out


def animation(t,times,tracks,balls):
    coords = np.full((len(times),15,2),np.nan)
    pixels = np.full((2,len(times),15,2),np.nan)
    for i,row in enumerate(tracks):
        for slot,p in enumerate(row+[balls[i]]):
            if p:
                coords[i,slot] = p.xy
                for cam,src in p.sources.items():
                    pixels[cam-1,i,slot] = src[:2]
    field = np.concatenate((interpolate(t,times,coords[:,:14],4,True),
                            interpolate(t,times,coords[:,14:],1)),axis=1)
    return field, [np.concatenate((interpolate(t,times,v[:,:14],2),
                                   interpolate(t,times,v[:,14:],1)),axis=1) for v in pixels]


def marker_positions(field):
    """Separate crowded badges on the map only. Keep ball and CSV coordinates exact."""
    exact = [914,171]+np.clip(field,0,1)*[528,820]
    pos = exact.copy()
    valid = np.flatnonzero(np.isfinite(pos[:,0]))
    for _ in range(5):
        for i in valid:
            if i==14:
                continue
            others = valid[valid!=i]
            diff = pos[i]-pos[others]
            dist = np.linalg.norm(diff,axis=1)
            for j in np.flatnonzero(dist<33):
                other = others[j]
                unit = diff[j]/dist[j] if dist[j]>.01 else np.array([1.,0.])
                push = (33-dist[j])*unit
                if other==14:
                    pos[i] += push*.8
                else:
                    pos[i] += push*.5
                    pos[other] -= push*.5
        pos = np.clip(pos,exact-19,exact+19)
        pos = np.clip(pos,[914,171],[1442,991])
    return pos


def draw(base,pts,lag,t,row,field,source,ball,start,end,output):
    im = base.copy()
    text(im,clock(t),1890,38,34,WHITE,True,'right')
    for c,y in enumerate((94,580)):
        idx = closest(pts[c],t+c*lag)
        frame = read_image(c+1,idx,output/'cache')
        camera = im[y:y+468,26:858]
        camera[:] = cv2.resize(frame,(832,468),interpolation=cv2.INTER_LINEAR)
        cv2.rectangle(camera,(0,0),(139,34),INK,-1)
        text(camera,f'KAMERA  {c+1}',13,17,18,WHITE,True)
        for slot,pos in enumerate(source[c]):
            if not np.all(np.isfinite(pos)):
                continue
            x,b = np.rint(pos*.65).astype(int)
            if slot==14:
                cv2.circle(camera,(x,b),13,INK,5,AA)
                cv2.circle(camera,(x,b),13,GOLD,3,AA)
            else:
                b = min(b+11,457)
                cv2.circle(camera,(x,b),10,WHITE,-1,AA)
                cv2.circle(camera,(x,b),9,COLORS[slot],-1,AA)
                text(camera,slot%7+1,x,b,13,WHITE,True,'middle')
    for slot,pos in enumerate(marker_positions(field)):
        if not np.all(np.isfinite(pos)):
            continue
        x,b = np.rint(pos).astype(int)
        if slot==14:
            cv2.circle(im,(x,b),10,INK,-1,AA)
            cv2.circle(im,(x,b),8,GOLD,-1,AA)
        else:
            cv2.circle(im,(x,b),17,INK,-1,AA)
            cv2.circle(im,(x,b),15,WHITE,-1,AA)
            cv2.circle(im,(x,b),13,COLORS[slot],-1,AA)
            text(im,slot%7+1,x,b,19,WHITE,True,'middle')
    src = [set(p.sources) for p in row if p]
    text(im,f'{len(src)} / 14',1868,129,28,GREEN,True,'right')
    for i,value in enumerate(({1,2},{1},{2})):
        text(im,src.count(value),1868,210+i*42,22,INK,True,'right')
    msg = 'Top bulunamadı'
    if ball:
        msg = 'İki kamera  ·  Top adayı' if len(ball.sources)==2 else f'Kamera {next(iter(ball.sources))}  ·  Top adayı'
    text(im,msg,1518,446,24,GREEN if ball else DIM,True)
    cv2.rectangle(im,(26,1062),(1894,1068),EDGE,-1)
    cv2.rectangle(im,(26,1062),(26+round(1868*(t-start)/(end-start)),1068),GREEN,-1)
    return im


def render(start=START, end=END, output=OUTPUT):
    pts,times,lag,costs,left,right,_,anchor,tracks,balls = analyse(start,end,output/'cache')
    _,summary = export(times,lag,costs,left,right,tracks,balls,anchor,start,end,output)
    base = board(summary,len(times),start,end)
    ticks = start + np.arange((end-start)*FPS)/FPS
    field,cameras = animation(ticks,times,tracks,balls[-1])

    def frame(i):
        n = closest(times,ticks[i])
        return draw(base,pts,lag,ticks[i],tracks[n],field[i],
                    [c[i] for c in cameras],balls[-1][n],start,end,output)
    candidates = [i for i,p in enumerate(balls[-1]) if p]
    preview = max(candidates, key=lambda i: (len(balls[-1][i].sources), balls[-1][i].score), default=None)
    sample = frame(closest(ticks,times[preview]) if preview is not None else len(ticks)//2)
    (output/'onizleme.jpg').write_bytes(cv2.imencode('.jpg',sample,[1,92])[1].tobytes())
    tmp = output/'pilot.part.mp4'
    with VideoWriter(tmp,FPS) as video:
        for i in range(len(ticks)):
            video.write(frame(i))
            if i%250==0:
                print(f'Video {i}/{len(ticks)}',flush=True)
    tmp.replace(output/'pilot.mp4')


def export(times,lag,costs,left,right,tracks,balls,anchor,start,end,output):
    counts,summary = stats(tracks,balls)
    result = dict(start=start,end=end,player_model="PitchVision_V4.pt",ball_model="ball_v2.pt",
                  player_counts='joint_track_sources',step=DT,samples=len(times),cam2_offset=lag,
                  seed_time=times[anchor],sync_costs=costs.tolist(),counts=summary)
    print(json.dumps(result,indent=2),flush=True)
    (output/'ozet.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    with (output/'olcum.csv').open('w',encoding='utf-8-sig',newline='') as f:
        out = csv.writer(f,delimiter=';')
        out.writerow(['saniye','k1_pts','k2_pts','k1_oyuncu','k2_oyuncu','ortak_oyuncu',
                      'iki_acida','yalniz_k1','yalniz_k2','k1_top','k2_top','ortak_top','top_u','top_v'])
        for i,t in enumerate(times):
            src = [set(p.sources) for p in tracks[i] if p]
            ball = balls[2][i]
            out.writerow([round(t,3),left[i].time,right[i].time,*counts[i],
                          src.count({1,2}),src.count({1}),src.count({2}),
                          *(int(x[i] is not None) for x in balls),
                          *(ball.xy.round(5) if ball else ('',''))])
    with (output/'oyuncular.csv').open('w',encoding='utf-8-sig',newline='') as f:
        out = csv.writer(f,delimiter=';')
        out.writerow(['saniye','takim','sanal_no','u','v','kamera1','kamera2'])
        for t,row in zip(times,tracks):
            for i,p in enumerate(row):
                if p:
                    out.writerow([round(t,3),'Kırmızı' if i<7 else 'Mavi',i%7+1,
                                  *p.xy.round(5),int(1 in p.sources),int(2 in p.sources)])
    return counts,summary


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description="Çift kamera analizi")
    parser.add_argument("--short", action="store_true", help="04:40–04:46 kesitini işle")
    if parser.parse_args().short:
        from .dual_source import prepare
        window = (280,286,OUTPUT/"kisa")
        prepare(*window)
        render(*window)
    else:
        render()
