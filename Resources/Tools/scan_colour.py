#!/usr/bin/env python3
"""Applies a record colour from a reference photo, keeping label and alpha intact.

This explicit colour trial changes no shape, orientation, names or missing parts."""
import argparse,json
from pathlib import Path
import cv2,numpy as np
from PIL import Image
Image.MAX_IMAGE_PIXELS=None
AUTO_DELTA=12.
LABEL_RAMP=.0008  # transition label-vinyl (part of the radius). Was .0035: left a narrow purple band along the label (HNY magenta, 25 Nov 2026)
AB_KEEP=.5        # part of the own colour variation (grooves, transparency) that stays. Was .25: made the vinyl flat (the owner chose .5, 25 Nov 2026)
SMALLEST_DISC=.1  # smaller than a tenth of the photo is not a usable record
BACKLIT_GAIN=3.   # label gain above this factor: backlit photo (label black, vinyl light), then the photo's own exposure applies # ΔE (Lab) between scan and Discogs photo above which Sleeve makes a colour proposal itself

# Colour space of the reference photo. iPhone photos are Display P3: read as sRGB the record colour is too pale
# (measured on pink vinyl: saturation 57.7 instead of 67.3). So the photo is converted to linear sRGB without
# clipping, and Lab (D65, as in OpenCV) is computed directly from that.
P3_TO_SRGB=np.linalg.inv(np.array([[.4124,.3576,.1805],[.2126,.7152,.0722],[.0193,.1192,.9505]]))@np.array([[.4866,.2657,.1982],[.2290,.6917,.0793],[0,.0451,1.0439]])

def profile_name(image):
 icc=image.info.get('icc_profile')
 if not icc:return None
 try:
  import io
  from PIL import ImageCms
  return ImageCms.getProfileDescription(ImageCms.ImageCmsProfile(io.BytesIO(icc))).strip()
 except Exception:return None

def as_srgb_image(image):
 """Converts a profile other than P3 (for example Adobe RGB) to sRGB through ImageCms; P3 and sRGB stay as they are."""
 name=profile_name(image)
 if not name or 'P3' in name or 'sRGB' in name:return image
 try:
  import io
  from PIL import ImageCms
  return ImageCms.profileToProfile(image.convert('RGB'),ImageCms.ImageCmsProfile(io.BytesIO(image.info['icc_profile'])),ImageCms.createProfile('sRGB'))
 except Exception:return image

def linear(rgb,p3=False):
 """RGB (0..1, last axis R,G,B) to linear sRGB; converted and not clipped for P3."""
 c=np.asarray(rgb,np.float32);lin=np.where(c<=.04045,c/12.92,((c+.055)/1.055)**2.4)
 return (lin@P3_TO_SRGB.T.astype(np.float32)) if p3 else lin

def lab_linear(lin):
 X=lin@np.array([[.4124,.3576,.1805],[.2126,.7152,.0722],[.0193,.1192,.9505]],np.float32).T/np.array([.950456,1,1.088754],np.float32)
 f=np.where(X>.008856,np.cbrt(np.maximum(X,0)),7.787*X+16/116)
 return np.stack([116*f[...,1]-16,500*(f[...,0]-f[...,1]),200*(f[...,1]-f[...,2])],-1)

def unshadowed(lab,mask,scale=1.):
 """Shadow (for example of fingers behind the record) does not count: clearly darker than the record, with a margin
 around it."""
 L=lab[...,0];m=np.median(L[mask]);k=max(3,int(round(15*scale))|1)
 shadow=cv2.dilate((mask&(L<m-6)).astype(np.uint8),np.ones((k,k),np.uint8))>0
 keep=mask&~shadow
 return (keep if keep.sum()>=.3*mask.sum() else mask),float(shadow[mask].mean())

def swatch(image,reference=False):
 a=image.copy();a.thumbnail((1000,1000));rgb=np.asarray(a.convert('RGB'));h,w=rgb.shape[:2]
 yy,xx=np.ogrid[:h,:w];r=np.hypot(xx-w/2,yy-h/2)/(min(w,h)/2)
 mask=(r>.47)&(r<.80)
 if image.mode=='RGBA':mask&=np.asarray(a.getchannel('A'))>250
 hsv=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV)
 if reference:
  chroma=mask&(hsv[:,:,1]>60)&(hsv[:,:,2]>60)
  if chroma.sum()<.02*mask.size:raise ValueError('The reference photo has too little colored record outside the label.')
  mask=chroma
  lab=lab_linear(linear(rgb/255.,'P3' in (profile_name(image) or '')))
  mask,_=unshadowed(lab,mask,a.size[0]/1000)
  return np.median(lab[mask],axis=0)
 lab=cv2.cvtColor(rgb.astype(np.float32)/255,cv2.COLOR_RGB2LAB)
 return np.median(lab[mask],axis=0)

def discogs_proposal(path,images):
 """Finds the Discogs photos (BGR) of this record (the label matches) and compares the record colour. The photo is
 placed in the orientation of the scan, so swatch() measures the same ring. Returns None without a usable colour
 photo."""
 import scan_discogs as D
 with Image.open(path) as im:raw=im.convert('RGBA');raw.thumbnail((1000,1000))
 ours=D.on_white(cv2.cvtColor(np.asarray(raw),cv2.COLOR_RGBA2BGRA))
 best=None
 for count,index,M in D.matches(ours,images)[:4]:
  aligned=cv2.warpAffine(images[index],cv2.invertAffineTransform(M),(ours.shape[1],ours.shape[0]),flags=cv2.INTER_AREA,borderValue=(0,0,0))
  photo=Image.fromarray(cv2.cvtColor(aligned,cv2.COLOR_BGR2RGB))
  try:target=swatch(photo,True)
  except ValueError:continue
  if best is None or count>best['matches']:best={'matches':count,'photo':index+1,'reference':photo,'target':target}
 if best is None:return None
 best['source']=swatch(raw);best['delta']=float(np.linalg.norm(best['target']-best['source']))
 return best

# Hue range (Lab angle in degrees) per Discogs colour name. Neutral colours (silver, black, clear …) and mixtures
# (marbled, splatter) are left out on purpose: Discogs photos of those are lit too differently to rely on.
HUES={'red':(10,42),'orange':(43,75),'yellow':(76,105),'gold':(60,100),'green':(110,200),
      'turquoise':(180,230),'blue':(220,300),'purple':(290,330),'magenta':(320,355),'pink':(330,30)}

def fits(lab,name):
 hue=np.degrees(np.arctan2(lab[2],lab[1]))%360;lo,hi=HUES[name]
 return float(np.hypot(lab[1],lab[2]))>=8 and (lo<=hue<=hi if lo<hi else hue>=lo or hue<=hi)

def vinyl_plan(paths,images,name):
 """Which record sides deviate from the Discogs colour name, and with which photo (whose hue does fit that name) can
 Sleeve make a proposal? One reference for the whole release: both sides are the same record."""
 if name not in HUES:return {},None
 proposals={path:discogs_proposal(path,images) for path in paths}
 usable=[p for p in proposals.values() if p and fits(p['target'],name)]
 if not usable:return {},None
 chosen=max(usable,key=lambda p:p['matches'])
 plan={}
 for path,p in proposals.items():
  with Image.open(path) as im:source=swatch(im.convert('RGBA'))
  if not fits(source,name):plan[path]=source
 return plan,chosen

def label_edge(raw,source,n=360):
 """Fact: the label ends where the record begins. Per direction from the centre: walk from outside to inside until the
 colour is no longer record colour. Returns the radius of the label per direction (part of the record radius), or
 None if this cannot be measured all around (then the fixed limit 0.34)."""
 a=raw.copy();a.thumbnail((2400,2400));rgb=np.asarray(a.convert('RGB'));h,w=rgb.shape[:2];R=min(w,h)/2
 lab=cv2.cvtColor(rgb.astype(np.float32)/255,cv2.COLOR_RGB2LAB)
 radii=np.arange(.42,.27,-.5/R);out=np.full(n,np.nan,np.float32)
 inner=lab[int(h/2-.2*R):int(h/2+.2*R),int(w/2-.2*R):int(w/2+.2*R)].reshape(-1,3)
 paper=np.median(inner,axis=0);gap=float(np.linalg.norm(paper-source))
 if gap<15:return None                                   # label and record look too much alike
 for k in range(n):
  t=2*np.pi*k/n;xs=(w/2+radii*R*np.cos(t)).astype(int).clip(0,w-1);ys=(h/2+radii*R*np.sin(t)).astype(int).clip(0,h-1)
  d=np.linalg.norm(lab[ys,xs]-source,axis=1)
  off=np.nonzero(d>.5*gap)[0]
  if len(off) and off[0]>3:out[k]=radii[off[0]-1]         # the last radius that is still record
 if np.isnan(out).mean()>.2:return None
 med=np.nanmedian(out);out=np.where(np.isnan(out),med,out)
 pad=np.r_[out[-8:],out,out[:8]];out=np.array([np.median(pad[i:i+17]) for i in range(n)],np.float32)   # smooth over about 8 degrees
 if not (.30<=out.min() and out.max()<=.40) or out.std()>.012:return None
 return out

def label_gain(scan_label,photo_label_lin):
 """Evens out the exposure of the photo on the label (the same paper in scan and photo). Fact: with backlight (record
 in front of the window) the paper label lets no light through and is black, while the vinyl does: then the label
 is no measure of exposure (HNY magenta IMG_4532: gain x12-48) and the photo keeps its own exposure."""
 gain=linear(scan_label)/np.maximum(photo_label_lin,1e-4);note={'label_gain_rgb':[round(float(g),3) for g in gain]}
 if gain.max()>BACKLIT_GAIN or gain.min()<1/BACKLIT_GAIN:
  gain=np.ones(3,np.float32);note['label_exposure']='backlit photo: label much darker than in the scan; photo exposure kept'
 return gain.astype(np.float32),note

def photo_target(raw,reference):
 """Fact: your photo shows the same record with the same label. The label locates the record in the photo (wherever it
 lies) and is the same paper in scan and photo: that evens out the exposure and colour cast of the photo with the
 scan. After that the record colour of the photo is the measure. Returns (Lab, explanation), or None if the label
 cannot be found in the photo."""
 import scan_discogs as D
 small=raw.copy();small.thumbnail((1000,1000))
 ours=D.on_white(cv2.cvtColor(np.asarray(small),cv2.COLOR_RGBA2BGRA))
 photo=cv2.cvtColor(np.asarray(reference.convert('RGB')),cv2.COLOR_RGB2BGR)
 k=2000/max(photo.shape[:2])
 if k<1:photo=cv2.resize(photo,None,fx=k,fy=k,interpolation=cv2.INTER_AREA)
 found=D.matches(ours,[photo])
 if not found or found[0][0]<25:return None
 M=found[0][2];h,w=ours.shape[:2]
 # Fact: the record has a size on the photo. If everything falls on (almost) one point, the label was not recognised
 # (Graduated Fool green side B on the photo of side A: scale 0.000, 26 points -> the record became white).
 if np.hypot(M[0,0],M[1,0])*min(w,h)<SMALLEST_DISC*min(photo.shape[:2]):return None
 inv=cv2.invertAffineTransform(M)
 aligned=cv2.warpAffine(photo,inv,(w,h),flags=cv2.INTER_AREA,borderValue=(0,0,0))
 inside=cv2.warpAffine(np.full(photo.shape[:2],255,np.uint8),inv,(w,h),flags=cv2.INTER_NEAREST)>0
 yy,xx=np.ogrid[:h,:w];r=np.hypot(xx-w/2,yy-h/2)/(min(w,h)/2)
 alpha=np.asarray(small.getchannel('A'))>250
 p3='P3' in (profile_name(reference) or '')
 label=(r>.14)&(r<.29)&inside&alpha
 if label.sum()<500:return None
 rgb=aligned[:,:,::-1].astype(np.float32)/255
 photo_lin=linear(rgb,p3)
 scan_label=np.median(ours[label][:,::-1].astype(np.float32)/255,axis=0);photo_label=np.median(rgb[label],axis=0)
 note={'matches':int(found[0][0]),'photo_profile':'Display P3' if p3 else 'sRGB'}
 if photo_label.max()>.98 or photo_label.min()<.08:
  # label overexposed or too dark (black label in backlight): no measure of exposure, the photo keeps its own exposure
  gain=np.ones(3,np.float32);note['label_exposure']='label too dark or too bright to match exposure; photo exposure kept'
 else:
  gain,extra=label_gain(scan_label,np.median(photo_lin[label],axis=0));note.update(extra)
 ring=(r>.47)&(r<.80)&inside&alpha
 if ring.sum()<.3*((r>.47)&(r<.80)).sum():return None                # not enough of the record is on the photo
 lab=lab_linear(np.maximum(photo_lin*gain,0))
 ring,shadow=unshadowed(lab,ring,w/1000)
 note['shadow_left_out']=round(shadow,3)
 return np.median(lab[ring],axis=0),note

def shared_target(paths,reference):
 """Fact: all sides are the same record, and a photo usually shows only one side. The side whose label is recognised
 best on the photo gives the colour for all sides. None: no label recognised (then the ring around the centre of
 the photo)."""
 best=None
 with Image.open(reference) as ref:
  ref=as_srgb_image(ref)
  for path in paths:
   with Image.open(path) as im:raw=im.convert('RGBA')
   raw.thumbnail((1000,1000))
   try:found=photo_target(raw,ref)
   except Exception:found=None
   if found and (best is None or found[1]['matches']>best[1]['matches']):best=found
 return best

def recolor(src,reference,dst,strength=1.,progress=None,lightness=0.,vividness=1.,shared=None):
 with Image.open(src) as im:raw=im.convert('RGBA')
 source=swatch(raw);how={'reference':'ring around the photo centre'}
 with Image.open(reference) as ref:
  ref=as_srgb_image(ref)
  found=shared
  if found is None:
   try:found=photo_target(raw,ref)
   except Exception:found=None
  if found:
   target,note=found
   how={'reference':'record located by its label; '+('photo exposure kept (label too dark or too bright to match)' if 'label_exposure' in note else 'exposure matched on the label')+(f"; {round(100*note.get('shadow_left_out',0))}% shadow left out" if note.get('shadow_left_out') else ''),**note}
  else:target=swatch(ref,True)
 # your choice in the colour panel: Brightness (L points) and Saturation (factor on a/b)
 target=np.asarray(target,np.float32).copy();target[0]=np.clip(target[0]+lightness,0,100);target[1:]=target[1:]*vividness
 how={**how,'lightness':float(lightness),'vividness':float(vividness)}
 w,h=raw.size;out=raw;xs=np.arange(w,dtype=np.float32)[None,:]
 edge=label_edge(raw,source)
 if progress:progress(0.,"Applying color")
 for y in range(0,h,256):
  block=np.array(raw.crop((0,y,w,min(y+256,h))))
  yy=np.arange(y,min(y+256,h),dtype=np.float32)[:,None]
  r=np.hypot(xs-w/2,yy-h/2)/(min(w,h)/2)
  if edge is None:weight=np.clip((r-.34)/.018,0,1)
  else:
   # colour up to the measured edge of the label (transition of about 0.5 mm), so no dark ring remains
   at=edge[(np.degrees(np.arctan2(yy-h/2,xs-w/2))%360/360*len(edge)).astype(int)%len(edge)]
   weight=np.clip((r-at)/LABEL_RAMP,0,1)
  weight=weight*strength*(block[:,:,3]>0)
  lab=cv2.cvtColor(block[:,:,:3].astype(np.float32)/255,cv2.COLOR_RGB2LAB)
  desired=lab.copy();desired[:,:,0]=target[0]+(lab[:,:,0]-source[0])*.85
  desired[:,:,1:]=target[1:]+(lab[:,:,1:]-source[1:])*AB_KEEP
  lab=lab*(1-weight[:,:,None])+desired*weight[:,:,None]
  rgb=(cv2.cvtColor(lab,cv2.COLOR_LAB2RGB).clip(0,1)*255+.5).astype(np.uint8)
  rgb[weight==0]=block[:,:,:3][weight==0];block[:,:,:3]=rgb
  out.paste(Image.fromarray(block),(0,y))
  if progress:progress(min(y+256,h)/h,"Applying color")
 if progress:progress(None,"Saving color suggestion")
 metadata={key:raw.info[key] for key in ('dpi','icc_profile') if key in raw.info}
 out.save(dst,compress_level=3,**metadata)
 print(json.dumps({'source':str(src),'reference':str(reference),'output':str(dst),'strength':strength,'source_lab':source.tolist(),'reference_lab':np.asarray(target).tolist(),'label_protected_to_radius':.34 if edge is None else [round(float(edge.min()),4),round(float(edge.max()),4)],**how},indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('source');p.add_argument('reference');p.add_argument('output');p.add_argument('--strength',type=float,default=1.);p.add_argument('--lightness',type=float,default=0.);p.add_argument('--vividness',type=float,default=1.)
 a=p.parse_args();assert 0<=a.strength<=1
 recolor(a.source,a.reference,a.output,a.strength,lightness=a.lightness,vividness=a.vividness)
