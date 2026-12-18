import sys,io,json,base64,types
from pathlib import Path
import numpy as np
from PIL import Image
sys.path.insert(0,str(Path(__file__).resolve().parent/'vendor'))
# The bundled read-only DragonFF parser imports a Blender-only stripifier even
# though ProFashion only reads DFF/TXD files. Supply a no-op stub for that unused
# writer helper so a clean Windows install needs no separate DragonFF package.
for _name in ('gtaLib.pyffi','gtaLib.pyffi.utils','gtaLib.pyffi.utils.tristrip'):
 if _name not in sys.modules:sys.modules[_name]=types.ModuleType(_name)
sys.modules['gtaLib.pyffi.utils'].tristrip=sys.modules['gtaLib.pyffi.utils.tristrip']
sys.modules['gtaLib.pyffi.utils.tristrip'].stripify=lambda *a,**k:([],None)
from gtaLib.dff import dff
from gtaLib.txd import txd

def read_model(path,require_head=True):
 d=dff();d.load_file(str(path));
 if len(d.clumps)!=1 or len(d.clumps[0].geometry_list)!=1:raise ValueError('حالياً يدعم المحرّك موديل ped بكتلة هندسة واحدة فقط')
 c=d.clumps[0];g=c.geometry_list[0];v=np.array(g.vertices);uv=np.array(g.uv_layers[0]) if g.uv_layers else np.zeros((len(v),2));tri=np.array([[t.a,t.b,t.c] for t in g.triangles]);skin=g.extensions.get('skin');head=np.zeros(len(v),bool);head_weight=np.zeros(len(v),float);anatomy=np.zeros(len(v),int)
 if skin:
  ids=np.array(skin.vertex_bone_indices);ws=np.array(skin.vertex_bone_weights)
  # Use HAnim mapping, not frame index.
  root=next((f.bone_data for f in c.frame_list if f.bone_data and f.bone_data.header.bone_count),None)
  headids=[f.bone_data.header.id for f in c.frame_list if f.bone_data and any(k in f.name.lower() for k in ['head','jaw','brow'])]
  boneids=[next((b.index for b in root.bones if b.id==i),i) if root else i for i in headids]
  head_weight=(np.isin(ids,boneids)*ws).sum(axis=1)
  head=head_weight>.35
  anatomical={}
  if root:
   names={f.bone_data.header.id:f.name.lower() for f in c.frame_list if f.bone_data}
   for bone in root.bones:
    name=names.get(bone.id,'')
    anatomical[bone.index]=2 if any(k in name for k in ['thigh','calf','foot','toe','pelvis']) else (1 if any(k in name for k in ['head','jaw','brow','neck','hand','finger']) else 0)
  dominant=ids[np.arange(len(v)),ws.argmax(axis=1)]
  anatomy=np.array([anatomical.get(int(i),0) for i in dominant])

 if require_head and not head.any():raise ValueError('No head skin weights found')
 pose_data=None
 if skin and getattr(skin,'bone_matrices',None):
  root=next((f.bone_data for f in c.frame_list if f.bone_data and f.bone_data.header.bone_count),None)
  if root:
   id_to_idx={int(b.id):int(b.index) for b in root.bones}
   idx_to_id={int(b.index):int(b.id) for b in root.bones}
   frame_to_bidx={}
   for fi,f in enumerate(c.frame_list):
    if f.bone_data and int(f.bone_data.header.id) in id_to_idx:
     frame_to_bidx[fi]=id_to_idx[int(f.bone_data.header.id)]
   bone_parents={}
   for fi,bidx in frame_to_bidx.items():
    pf=c.frame_list[fi].parent
    while pf>=0 and pf not in frame_to_bidx:
     pf=c.frame_list[pf].parent
    bone_parents[bidx]=frame_to_bidx.get(pf,-1)
   pose_data=dict(
    bone_indices=np.array(skin.vertex_bone_indices,dtype=int),
    bone_weights=np.array(skin.vertex_bone_weights,dtype=np.float64),
    bone_matrices=np.array([np.array(bm,dtype=np.float64).reshape(4,4).T for bm in skin.bone_matrices],dtype=np.float64),
    bone_parents=bone_parents,
    id_to_idx=id_to_idx,
    idx_to_id=idx_to_id,
   )
 return dict(v=v,uv=uv,tri=tri,head=head,head_weight=head_weight,anatomy=anatomy,pose_data=pose_data,
  tri_material=np.array([t.material for t in g.triangles],int),
  material_names=[mat.textures[0].name if mat.textures else '' for mat in g.materials],
  material_colors=[list(mat.color) for mat in g.materials])

def read_dictionary(path):
 t=txd();t.load_file(str(path));items=[]
 if not 1<=len(t.native_textures)<=64:raise ValueError('يدعم القاموس من 1 إلى 64 خامة')
 pixels=0
 for i,x in enumerate(t.native_textures):
  pixels+=x.width*x.height
  if x.width*x.height>2_000_000 or pixels>12_000_000:raise ValueError('حجم خامات TXD يتجاوز حدود المعالجة')
  rgba=x.to_rgba()
  if rgba is None:raise ValueError('تعذّر فك الخامة: '+x.name)
  im=Image.frombytes('RGBA',(x.width,x.height),bytes(rgba))
  items.append(dict(index=i,name=x.name,image=im,width=x.width,height=x.height,platform=int(x.platform_id)))
 return items

def read_texture(path,index=0):
 items=read_dictionary(path)
 if not 0<=index<len(items):raise ValueError('رقم خامة غير صالح')
 return items[index]['image']

def bind_materials(m,items,require_head=True):
 lookup={}
 for item in items:
  key=item['name'].casefold()
  if key in lookup:raise ValueError('أسماء خامات TXD مكرّرة؛ يلزم إزالة الالتباس أولاً')
  lookup[key]=item['index']
 mats=[];images=[];missing_names=[]
 for i,name in enumerate(m['material_names']):
  if name and name.casefold() in lookup:
   idx=lookup[name.casefold()];image=items[idx]['image']
  else:
   # v24n: a material whose texture is not in the TXD (e.g. 290 'rose': materials 'rosenberg' + 'rose', TXD holds only
   # 'rose') is treated as a plain colour instead of aborting the whole skin; it is an error only if NO texture matches.
   if name:missing_names.append(name)
   idx=-1;image=Image.new('RGBA',(2,2),tuple(m['material_colors'][i]))
  mats.append(idx);images.append(image)
 named=[n for n in m['material_names'] if n]
 if named and len(missing_names)==len(named):raise ValueError('خامة DFF غير موجودة في TXD: '+missing_names[0])
 if m['tri_material'].max()>=len(mats):raise ValueError('فهرس مادة DFF غير صالح')
 m['tri_texture']=np.array([mats[i] for i in m['tri_material']],int)
 m['material_texture']=mats
 scores=np.zeros(len(items))
 if m['head'].any():
  # Prefer forward-facing mid/lower head surfaces over hats and hair.
  hv=m['v'][m['head']];lo,hi=hv[:,0].min(),hv[:,0].max();depth=np.median(hv[:,1])
  for j,t in enumerate(m['tri']):
   idx=m['tri_texture'][j]
   if idx<0 or not m['head'][t].all():continue
   v=m['v'][t];c=v.mean(0);height=(c[0]-lo)/max(hi-lo,1e-8)
   if .10<height<.80 and c[1]>=depth:
    scores[idx]+=abs(np.cross(v[1]-v[0],v[2]-v[0])[1])
  if scores.max()==0:
   for j,t in enumerate(m['tri']):
    idx=m['tri_texture'][j]
    if idx>=0 and m['head'][t].all():scores[idx]+=1
 if scores.max()==0 and not require_head:
  for j,t in enumerate(m['tri']):
   idx=m['tri_texture'][j]
   if idx>=0:
    v=m['v'][t]
    scores[idx]+=0.5*float(np.linalg.norm(np.cross(v[1]-v[0],v[2]-v[0])))
 if scores.max()==0:raise ValueError('لا توجد خامة مرتبطة بمثلثات السكن')
 return int(scores.argmax()),images

def raster_tri(q,w,h):
 x0=max(0,int(np.floor(q[:,0].min())));x1=min(w-1,int(np.ceil(q[:,0].max())));y0=max(0,int(np.floor(q[:,1].min())));y1=min(h-1,int(np.ceil(q[:,1].max())))
 if x1<x0 or y1<y0:return None
 a,b,c=q;det=(b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])
 if abs(det)<1e-8:return None
 xs=np.arange(x0,x1+1,dtype=np.float64)+.5;ys=np.arange(y0,y1+1,dtype=np.float64)+.5
 u=((b[0]-xs[None,:])*(c[1]-ys[:,None])-(b[1]-ys[:,None])*(c[0]-xs[None,:]))/det
 vv=((xs[None,:]-a[0])*(c[1]-a[1])-(ys[:,None]-a[1])*(c[0]-a[0]))/det
 z=1.0-u-vv;mask=(u>=-1e-6)&(vv>=-1e-6)&(z>=-1e-6)
 if not mask.any():return None
 iy,ix=np.nonzero(mask)
 return iy+y0,ix+x0,np.column_stack((u[iy,ix],vv[iy,ix],z[iy,ix]))

def raster_tri_repeat(q,w,h):
 # Rasterize each integer-shifted copy that intersects this UV tile.
 q=np.asarray(q,float)
 kx0=int(np.ceil(-q[:,0].max()/w));kx1=int(np.floor((w-q[:,0].min())/w))
 ky0=int(np.ceil(-q[:,1].max()/h));ky1=int(np.floor((h-q[:,1].min())/h))
 regions=[]
 for ky in range(ky0,ky1+1):
  for kx in range(kx0,kx1+1):
   region=raster_tri(q+np.array([kx*w,ky*h]),w,h)
   if region is not None:regions.append(region)
 if not regions:return None
 if len(regions)==1:return regions[0]
 return tuple(np.concatenate([r[i] for r in regions],axis=0) for i in range(3))

def _in_photo(mapped,w,h,margin=1.5):
 """True where a mapped source coordinate lies inside the photo (NaN-safe)."""
 x=mapped[...,0];y=mapped[...,1]
 with np.errstate(invalid='ignore'):
  return np.isfinite(x)&np.isfinite(y)&(x>=margin)&(x<=w-1-margin)&(y>=margin)&(y<=h-1-margin)


def bilinear(arr,p):
 h,w=arr.shape[:2];x=np.clip(p[:,0],0,w-1);y=np.clip(p[:,1],0,h-1);a=x.astype(int);b=y.astype(int);c=np.minimum(a+1,w-1);d=np.minimum(b+1,h-1);fx=(x-a)[:,None];fy=(y-b)[:,None];return arr[b,a]*(1-fx)*(1-fy)+arr[b,c]*fx*(1-fy)+arr[d,a]*(1-fx)*fy+arr[d,c]*fx*fy

def bilinear_repeat(arr,p):
 # Texture addressing wraps at integer UV periods, including the interpolation seam.
 h,w=arr.shape[:2];x=np.mod(p[:,0],w);y=np.mod(p[:,1],h);a=x.astype(int);b=y.astype(int);c=(a+1)%w;d=(b+1)%h;fx=(x-a)[:,None];fy=(y-b)[:,None];return arr[b,a]*(1-fx)*(1-fy)+arr[b,c]*fx*(1-fy)+arr[d,a]*(1-fx)*fy+arr[d,c]*fx*fy

def projection(m,size=512,angle=0):
 v=m['v'];hv=v[m['head']];lo,hi=hv[:,0].min(),hv[:,0].max();span=(hi-lo)*1.18;cx=np.median(hv[:,2]);cy=(hi+lo)/2;ang=np.radians(angle);hor=(v[:,2]-cx)*np.cos(ang)+v[:,1]*np.sin(ang);dep=v[:,1]*np.cos(ang)-(v[:,2]-cx)*np.sin(ang);screen=np.stack([size/2+hor/span*size,size/2-(v[:,0]-cy)/span*size],1);return screen,dep,span

def render(m,tex,size=512,angle=0,material_textures=None,alpha_test=False):
 pos,dep,_=projection(m,size,angle);zbuf=np.full((size,size),-1e9);out=np.zeros((size,size,4),np.uint8);out[:]=[27,33,44,255];uv=m['uv'];faceid=np.full((size,size),-1,int)
 if material_textures is not None:
  mat_arrays=[np.array(im.convert('RGBA')) for im in material_textures]
  mat_sizes=[np.array(im.size,dtype=np.float64) for im in material_textures]
  arr=coords=None
 else:
  arr=np.array(tex.convert('RGBA'));coords=uv*np.array([tex.width,tex.height])-.5
 drawn=0
 for i,t in enumerate(m['tri']):
  if not m['head'][t].any():continue
  r=raster_tri(pos[t],size,size)
  if r is None:continue
  yy,xx,b=r;z=b@dep[t];keep=z>zbuf[yy,xx]
  if not keep.any():continue
  yy=yy[keep];xx=xx[keep];b=b[keep];z=z[keep]
  if material_textures is not None:
   mi=m['tri_material'][i];tc=uv[t]*mat_sizes[mi]-.5
   px=bilinear_repeat(mat_arrays[mi],b@tc).astype(np.uint8)
  else:px=bilinear_repeat(arr,b@coords[t]).astype(np.uint8)
  if alpha_test:
   # v24: transparent texels (earrings, glasses, hair cards) have meaningless RGB; drawing them
   # produced solid cream/black bars in previews. Same threshold as render_full_body.
   vis=px[:,3]>=24
   if not vis.any():continue
   yy,xx,z,px=yy[vis],xx[vis],z[vis],px[vis]
  out[yy,xx]=px
  zbuf[yy,xx]=z;faceid[yy,xx]=i;drawn+=1
  if drawn%4==0:cpu_pace()
 cpu_pace()
 return Image.fromarray(out),faceid,zbuf


def _rodrigues_4x4(axis,deg,pivot):
 axis=np.asarray(axis,dtype=np.float64)
 n=np.linalg.norm(axis)
 if n<1e-9 or abs(deg)<1e-6:return np.eye(4,dtype=np.float64)
 k=axis/n
 th=np.radians(deg)
 K=np.array([[0.0,-k[2],k[1]],[k[2],0.0,-k[0]],[-k[1],k[0],0.0]],dtype=np.float64)
 R=np.eye(3,dtype=np.float64)+np.sin(th)*K+(1.0-np.cos(th))*(K@K)
 M=np.eye(4,dtype=np.float64)
 M[:3,:3]=R
 M[:3,3]=pivot-R@pivot
 return M


def pose_ped_naturally(m):
 """Apply a natural, relaxed studio pose via skeletal LBS and ensure upright orientation (in memory)."""
 posed=dict(m)
 pd=m.get('pose_data')
 v=np.asarray(m['v'],dtype=np.float64)
 if not pd:
  return posed
 id_to_idx=pd['id_to_idx']
 bm=pd['bone_matrices']
 parents=pd['bone_parents']
 n_bones=len(bm)
 if n_bones==0 or 1 not in id_to_idx or 5 not in id_to_idx:
  return posed
 bind_world=np.array([np.linalg.inv(bm[i]) for i in range(n_bones)],dtype=np.float64)
 pelvis_pos=bind_world[id_to_idx[1],:3,3]
 head_pos=bind_world[id_to_idx[5],:3,3]
 up=head_pos-pelvis_pos
 up_n=np.linalg.norm(up)
 if up_n<1e-6:return posed
 up=up/up_n
 if 32 in id_to_idx and 22 in id_to_idx:
  side=bind_world[id_to_idx[32],:3,3]-bind_world[id_to_idx[22],:3,3]
  side=side-np.dot(side,up)*up
  sn=np.linalg.norm(side)
  side=side/sn if sn>1e-6 else np.array([0.0,0.0,1.0])
 else:
  side=np.array([0.0,0.0,1.0])
 fwd=np.cross(side,up)
 fn=np.linalg.norm(fwd)
 fwd=fwd/fn if fn>1e-6 else np.array([0.0,1.0,0.0])
 side=np.cross(up,fwd)

 # Per-bone world-space delta transforms around each joint pivot
 deltas={}
 def add_rot(bone_id,axis,deg):
  if bone_id not in id_to_idx:return
  bidx=id_to_idx[bone_id]
  piv=bind_world[bidx,:3,3]
  D=_rodrigues_4x4(axis,deg,piv)
  deltas[bidx]=D@deltas[bidx] if bidx in deltas else D

 # Relax stiff A-pose / T-pose arms proportionally so wide torsos never clip
 if 32 in id_to_idx and 33 in id_to_idx:
  l_arm=bind_world[id_to_idx[33],:3,3]-bind_world[id_to_idx[32],:3,3]
  ln=np.linalg.norm(l_arm)
  if ln>1e-6:
   ang_l=float(np.degrees(np.arccos(np.clip(np.dot(l_arm/ln,-up),-1.0,1.0))))
   drop_l=min(15.5,max(0.0,(ang_l-10.0)*0.68))
   add_rot(32,fwd,-drop_l)
  add_rot(32,side,3.2)
 if 22 in id_to_idx and 23 in id_to_idx:
  r_arm=bind_world[id_to_idx[23],:3,3]-bind_world[id_to_idx[22],:3,3]
  rn=np.linalg.norm(r_arm)
  if rn>1e-6:
   ang_r=float(np.degrees(np.arccos(np.clip(np.dot(r_arm/rn,-up),-1.0,1.0))))
   drop_r=min(15.5,max(0.0,(ang_r-10.0)*0.68))
   add_rot(22,fwd,drop_r)
  add_rot(22,side,5.4)

 # Natural asymmetric shoulder, elbow & wrist bend (breaks robotic symmetry)
 add_rot(31,fwd,-2.0)
 add_rot(21,fwd,2.0)
 add_rot(33,side,9.5)
 add_rot(33,fwd,-3.5)
 add_rot(23,side,15.5)
 add_rot(23,fwd,4.0)
 add_rot(34,fwd,-4.5)
 add_rot(24,fwd,5.5)

 # Subtle editorial torso & head stance
 add_rot(3,up,3.2)
 add_rot(5,up,-2.4)
 add_rot(5,fwd,1.4)

 # Gentle knee/leg contrapposto (softens locked knees while keeping soles grounded)
 add_rot(51,side,2.5)
 add_rot(51,fwd,1.6)
 add_rot(52,side,-5.0)
 add_rot(53,side,2.5)

 # Propagate hierarchical world deltas in topological parent order
 posed_world=bind_world.copy()
 visited=set()
 def solve_bone(bidx):
  if bidx in visited:return
  p=parents.get(bidx,-1)
  if p>=0:
   solve_bone(p)
   local=np.linalg.inv(bind_world[p])@bind_world[bidx]
   w_no_delta=posed_world[p]@local
  else:
   w_no_delta=bind_world[bidx]
  if bidx in deltas:
   piv=w_no_delta[:3,3]
   # Rotate around the current posed joint pivot using the world-space delta rotation
   R_d=deltas[bidx][:3,:3]
   T_d=np.eye(4,dtype=np.float64)
   T_d[:3,:3]=R_d
   T_d[:3,3]=piv-R_d@piv
   posed_world[bidx]=T_d@w_no_delta
  else:
   posed_world[bidx]=w_no_delta
  visited.add(bidx)

 for bidx in range(n_bones):
  solve_bone(bidx)

 mats=np.einsum('bij,bjk->bik',posed_world,bm)
 ids=pd['bone_indices'];ws=pd['bone_weights']
 v_h=np.concatenate([v,np.ones((len(v),1),dtype=np.float64)],axis=1)
 v_out=np.zeros_like(v)
 for k in range(4):
  M_k=mats[ids[:,k]]
  v_k=np.einsum('nij,nj->ni',M_k,v_h)[:,:3]
  v_out+=ws[:,k:k+1]*v_k

 # Align sideways DFF models (e.g. 294 wuzimu) upright into canonical (up=+x, fwd=+y, left=+z)
 if up[0]<0.7:
  R_align=np.stack([up,fwd,side],axis=0)
  v_out=v_out@R_align.T

 posed['v']=v_out
 return posed


def render_full_body(m,material_textures,angle=0,render_w=760,render_h=1420,pitch=6.0,stage_side='left'):
 """Render the entire ped mesh with smooth 3-point studio lighting, neon rim light & perspective."""
 v=m['v']
 lo_y,hi_y=float(v[:,0].min()),float(v[:,0].max())
 v_height=max(hi_y-lo_y,1e-6)
 cx=float(0.5*(v[:,2].min()+v[:,2].max()))
 cy=0.5*(lo_y+hi_y)
 ang=np.radians(angle)
 p_rad=np.radians(pitch)
 cos_a,sin_a=np.cos(ang),np.sin(ang)
 cos_p,sin_p=np.cos(p_rad),np.sin(p_rad)

 hor=(v[:,2]-cx)*cos_a+v[:,1]*sin_a
 dep0=v[:,1]*cos_a-(v[:,2]-cx)*sin_a
 vert0=v[:,0]-cy

 # Slight downward camera pitch (5-7 deg) to match the marble floor perspective
 vert_cam=vert0*cos_p-dep0*sin_p
 dep=dep0*cos_p+vert0*sin_p
 cam_dist=6.4*v_height
 persp=cam_dist/np.maximum(cam_dist-dep,0.4*v_height)
 px=hor*persp
 py=vert_cam*persp

 w_span=max(float(px.max()-px.min()),1e-6)
 h_span=max(float(py.max()-py.min()),1e-6)
 p_cy=0.5*(float(py.min())+float(py.max()))
 scale=min((render_w*0.94)/w_span,(render_h*0.96)/h_span)
 screen=np.stack([render_w*0.5+px*scale,render_h*0.5-(py-p_cy)*scale],axis=1)

 # Compute smooth per-vertex normals in camera space (hor, vert_cam, dep) for crisp 3D lighting
 v_cam_space=np.stack([hor,vert_cam,dep],axis=1)
 tri=m['tri'];tri_mat=m['tri_material']
 tv_cam=v_cam_space[tri]
 f_normals=np.cross(tv_cam[:,1]-tv_cam[:,0],tv_cam[:,2]-tv_cam[:,0])
 v_normals=np.zeros_like(v_cam_space)
 np.add.at(v_normals,tri[:,0],f_normals)
 np.add.at(v_normals,tri[:,1],f_normals)
 np.add.at(v_normals,tri[:,2],f_normals)
 vn_len=np.linalg.norm(v_normals,axis=1,keepdims=True)
 v_normals=v_normals/np.maximum(vn_len,1e-8)

 # Studio 3-point lighting aligned with Angle 120 (upper-left key) + stage center Gold / outer Purple rim
 key_dir=np.array([-0.48,0.64,0.60],dtype=np.float64);key_dir/=np.linalg.norm(key_dir)
 fill_dir=np.array([0.45,0.25,0.85],dtype=np.float64);fill_dir/=np.linalg.norm(fill_dir)
 view_dir=np.array([0.0,0.0,1.0],dtype=np.float64)

 zbuf=np.full((render_h,render_w),-1e9,dtype=np.float64)
 out=np.zeros((render_h,render_w,4),dtype=np.uint8)
 uv=m['uv']
 mat_arrays=[np.array(im.convert('RGBA'),dtype=np.float32) for im in material_textures]
 mat_sizes=[np.array(im.size,dtype=np.float64) for im in material_textures]
 gold_col=np.array([255.0,210.0,125.0],dtype=np.float32)
 purple_col=np.array([180.0,76.0,255.0],dtype=np.float32)

 drawn=0
 for i,t in enumerate(tri):
  r=raster_tri(screen[t],render_w,render_h)
  if r is None:continue
  yy,xx,b=r;z=b@dep[t];keep=z>zbuf[yy,xx]
  if not keep.any():continue
  yy=yy[keep];xx=xx[keep];b=b[keep];z=z[keep]
  mi=int(tri_mat[i]);tc=uv[t]*mat_sizes[mi]-0.5
  rgba=bilinear_repeat(mat_arrays[mi],b@tc)
  vis=rgba[:,3]>=24.0
  if not vis.any():continue
  yy=yy[vis];xx=xx[vis];z=z[vis];rgba=rgba[vis];b_vis=b[vis]

  # Interpolate smooth vertex normals per pixel
  n_pix=b_vis@v_normals[t]
  n_pix=n_pix/np.maximum(np.linalg.norm(n_pix,axis=1,keepdims=True),1e-8)

  ndotl_key=np.clip(n_pix@key_dir,0.0,1.0)
  ndotl_fill=np.clip(n_pix@fill_dir,0.0,1.0)
  ndotv=np.clip(np.abs(n_pix@view_dir),0.0,1.0)

  # Balanced sculptural studio exposure: prevents flat skin & lifts dark clothing folds
  lum=(0.299*rgba[:,0]+0.587*rgba[:,1]+0.114*rgba[:,2])/255.0
  dark_lift=np.clip((0.26-lum)/0.26,0.0,1.0)*0.16
  shade=(0.68+0.26*ndotl_key+0.14*ndotl_fill+dark_lift)[:,None]

  # 3D Fresnel directional rim from stage center (gold) and side walls (purple)
  fresnel=(1.0-ndotv)**2.1
  if stage_side=='left':
   gold_w=np.clip(n_pix[:,0]*0.85+n_pix[:,1]*0.30,0.0,1.0)*fresnel
   purple_w=np.clip(-n_pix[:,0]*0.85+n_pix[:,1]*0.20,0.0,1.0)*fresnel
  else:
   gold_w=np.clip(-n_pix[:,0]*0.85+n_pix[:,1]*0.30,0.0,1.0)*fresnel
   purple_w=np.clip(n_pix[:,0]*0.85+n_pix[:,1]*0.20,0.0,1.0)*fresnel

  lit=rgba[:,:3]*shade.astype(np.float32)
  inv=np.clip(1.0-lit/255.0,0.20,1.0)
  lit=lit+(gold_w[:,None].astype(np.float32)*0.28)*gold_col*inv+(purple_w[:,None].astype(np.float32)*0.24)*purple_col*inv

  out[yy,xx,:3]=np.clip(lit,0.0,255.0).astype(np.uint8)
  out[yy,xx,3]=np.clip(rgba[:,3],0.0,255.0).astype(np.uint8)
  zbuf[yy,xx]=z
  drawn+=1
  if drawn%10==0:cpu_pace()
 cpu_pace()
 img=Image.fromarray(out,mode='RGBA')
 bbox=img.getbbox()
 if bbox:img=img.crop(bbox)
 return img

if __name__=='__main__':
 for n in ['VMAFF3','ogloc']:
  m=read_model('skinlab/models/'+n+'.dff');tex=read_texture('skinlab/models/'+n+'.txd');print(n,'head',m['v'][m['head']].min(0),m['v'][m['head']].max(0));tex.save('skinlab2/'+n+'_original.png')
  for a in [0,180,35]:render(m,tex,512,a)[0].save('skinlab2/'+n+'_view_'+str(a)+'.png')

# Automated face landmark alignment and mesh UV baking.
import hashlib,os,time
from collections import OrderedDict
import cv2
try:cv2.setNumThreads(1)
except Exception:pass
from scipy.interpolate import LinearNDInterpolator
from scipy.spatial import cKDTree
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
import threading
_DETECTOR=None
_LOCK=threading.Lock()
_LANDMARK_CACHE=OrderedDict()
_DEFAULT_RENDER_SIZE=max(256,min(512,int(os.getenv('ATELIER_RENDER_SIZE','320'))))
_CPU_PACE_S=max(0.0,float(os.getenv('ATELIER_CPU_PACE_MS','120'))/1000.0)
_MAX_CPU_RATIO=min(0.14,max(0.06,float(os.getenv('ATELIER_MAX_CPU_PCT','11'))/100.0))
_GOV_LOCK=threading.Lock()
_GOV_START_CPU=time.process_time()
_GOV_START_WALL=time.monotonic()

def reset_cpu_governor():
 global _GOV_START_CPU,_GOV_START_WALL
 with _GOV_LOCK:
  _GOV_START_CPU=time.process_time()
  _GOV_START_WALL=time.monotonic()-0.01

def cpu_pace(min_cpu_delta=0.0):
 global _GOV_START_CPU,_GOV_START_WALL
 with _GOV_LOCK:
  now_cpu=time.process_time()
  now_wall=time.monotonic()
  d_cpu=now_cpu-_GOV_START_CPU
  d_wall=now_wall-_GOV_START_WALL
  if d_cpu<0 or d_wall<0:
   _GOV_START_CPU=now_cpu
   _GOV_START_WALL=now_wall
   return
  needed_wall=d_cpu/_MAX_CPU_RATIO
  debt=needed_wall-d_wall
  if debt<-0.015:
   # Never bank >15ms of idle/network-wait time as a CPU burst credit on strict free hosts.
   _GOV_START_CPU=now_cpu
   _GOV_START_WALL=now_wall-0.015
   return
  while debt>0.002:
   chunk=min(0.04,debt)
   time.sleep(chunk)
   now_cpu=time.process_time()
   now_wall=time.monotonic()
   debt=(now_cpu-_GOV_START_CPU)/_MAX_CPU_RATIO-(now_wall-_GOV_START_WALL)
  if (now_wall-_GOV_START_WALL)>1.5:
   _GOV_START_CPU=now_cpu
   _GOV_START_WALL=now_wall

OVAL=[10,338,297,332,284,251,389,356,454,323,361,288,397,365,379,378,400,377,152,148,176,149,150,136,172,58,132,93,234,127,162,21,54,103,67,109]

def landmarks(im):
 global _DETECTOR
 orig_w,orig_h=im.size
 detect_im=im.convert('RGB')
 if max(detect_im.size)>384:
  detect_im.thumbnail((384,384),Image.Resampling.BILINEAR)
 rgb=np.ascontiguousarray(np.array(detect_im))
 key=(orig_w,orig_h,hashlib.blake2b(rgb.tobytes(),digest_size=16).digest())
 with _LOCK:
  cached=_LANDMARK_CACHE.get(key)
  if cached is not None:
   _LANDMARK_CACHE.move_to_end(key)
   return cached.copy()
  if _DETECTOR is None:
   _DETECTOR=vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(base_options=mp_python.BaseOptions(model_asset_path=str(Path(__file__).parent/'face_landmarker.task')),num_faces=2,min_face_detection_confidence=.25,min_face_presence_confidence=.25))
  cpu_pace()
  r=_DETECTOR.detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb))
  cpu_pace(0.004)
  if len(r.face_landmarks)!=1:raise ValueError('يلزم وجه واحد واضح وأمامي؛ تعذّر تحديد وجه واحد بثقة. لم يتم تصدير نتيجة تخمينية.')
  pts=np.array([[p.x*orig_w,p.y*orig_h]for p in r.face_landmarks[0][:468]])
  _LANDMARK_CACHE[key]=pts
  if len(_LANDMARK_CACHE)>4:_LANDMARK_CACHE.popitem(last=False)
  return pts.copy()


# ---------------------------------------------------------------------------------------------------------
# v24n: robust face detection on MODEL renders + automatic model orientation
# ---------------------------------------------------------------------------------------------------------
_DETECTOR_MODEL=None
_MODEL_LANDMARK_CACHE=OrderedDict()
_ORIENT_CACHE={}


def _model_detector():
 global _DETECTOR_MODEL
 if _DETECTOR_MODEL is None:
  _DETECTOR_MODEL=vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(base_options=mp_python.BaseOptions(model_asset_path=str(Path(__file__).parent/'face_landmarker.task')),num_faces=4,min_face_detection_confidence=.06,min_face_presence_confidence=.06))
 return _DETECTOR_MODEL


def _plausible_model_face(pts,size):
 """An upright, front-facing face of sensible size (rejects false positives and sideways heads)."""
 eyes=np.array([pts[[33,133]].mean(0),pts[[362,263]].mean(0)]);eye_distance=float(np.linalg.norm(eyes[0]-eyes[1]))
 if eye_distance<max(14.0,0.045*size):return False
 roll=abs(float(np.degrees(np.arctan2(eyes[1][1]-eyes[0][1],eyes[1][0]-eyes[0][0]))))
 if roll>28:return False
 if pts[152,1]-eyes[:,1].mean()<1.2*eye_distance:return False                      # chin well below the eyes
 if abs(pts[1,0]-eyes[:,0].mean())>0.7*eye_distance:return False                   # nose between the eyes
 return True


def landmarks_model(im):
 """Face landmarks of a RENDERED MODEL head. Unlike landmarks() (which must refuse an ambiguous photo), a render
 has exactly one face by construction, so: take the best plausible candidate when several are reported, and retry
 on padded / contrast-equalised copies when none is found."""
 size=max(im.size)
 base=np.ascontiguousarray(np.array(im.convert('RGB')))
 key=hashlib.blake2b(base.tobytes(),digest_size=16).digest()
 with _LOCK:
  cached=_MODEL_LANDMARK_CACHE.get(key)
  if cached is not None:return cached.copy()
 h0,w0=base.shape[:2]
 def clahe(a):
  lab=cv2.cvtColor(a,cv2.COLOR_RGB2LAB);lab[...,0]=cv2.createCLAHE(clipLimit=3.0,tileGridSize=(8,8)).apply(lab[...,0]);return cv2.cvtColor(lab,cv2.COLOR_LAB2RGB)
 def gamma_lift(a,g=1.35):
  lut=np.clip(((np.arange(256,dtype=np.float32)/255.0)**(1.0/g))*255.0,0,255).astype(np.uint8)
  return lut[a]
 def padded(a):
  p=int(.3*max(a.shape[:2]));bg=tuple(int(x) for x in a[2,2]);return cv2.copyMakeBorder(a,p,p,p,p,cv2.BORDER_CONSTANT,value=bg),p
 variants=[(base,0),(padded(base)[0],padded(base)[1]),(clahe(base),0)]
 pc,pp=padded(clahe(base));variants.append((pc,pp))
 pg,pgp=padded(gamma_lift(base));variants.append((pg,pgp))
 if max(h0,w0)<=400:                                   # small renders (320 px) give the detector little to see: also try 1.7x
  up=cv2.resize(base,(int(w0*1.7),int(h0*1.7)),interpolation=cv2.INTER_CUBIC);variants.append((up,0))
  pu,pup=padded(up);variants.append((pu,pup))
 best=None
 for arr,off in variants:
  h,w=arr.shape[:2];det=arr
  if max(h,w)>544:
   sc=544.0/max(h,w);det=cv2.resize(arr,(max(1,int(w*sc)),max(1,int(h*sc))),interpolation=cv2.INTER_AREA)
  with _LOCK:
   cpu_pace()
   r=_model_detector().detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=np.ascontiguousarray(det)))
  cpu_pace(0.004)
  for face in r.face_landmarks:
   pts=np.array([[p.x*w-off,p.y*h-off] for p in face[:468]])
   if w!=w0+2*off or h!=h0+2*off:pts=pts*np.array([w0/(w-2*off),h0/(h-2*off)])   # variant was resized: back to render pixels
   if not _plausible_model_face(pts,size):continue
   area=float((pts[:,0].max()-pts[:,0].min())*(pts[:,1].max()-pts[:,1].min()))
   if best is None or area>best[0]:best=(area,pts)
  if best is not None:break
 if best is None:raise ValueError('اكتشاف وجه الموديل غير موثوق')
 with _LOCK:
  _MODEL_LANDMARK_CACHE[key]=best[1]
  if len(_MODEL_LANDMARK_CACHE)>6:_MODEL_LANDMARK_CACHE.popitem(last=False)
 return best[1].copy()


def _proper_rotations():
 """The 24 axis-aligned proper rotations, most likely first: identity, rolls about the forward axis, then the rest."""
 import itertools
 out=[]
 for perm in itertools.permutations(range(3)):
  for signs in itertools.product((1,-1),repeat=3):
   R=np.zeros((3,3));
   for i,(p,sg) in enumerate(zip(perm,signs)):R[i,p]=sg
   if round(np.linalg.det(R))==1:out.append(R)
 def rank(R):
  forward_kept=np.allclose(R[:,1],[0,1,0])                   # forward axis maps to itself -> pure roll
  return (0 if np.allclose(R,np.eye(3)) else 1 if forward_kept else 2, float(np.abs(R-np.eye(3)).sum()))
 return sorted(out,key=rank)


def _face_frontal_score(pts,size):
 """How good (upright, large, frontal) a detected face is; None if it is not a plausible frontal face."""
 if not _plausible_model_face(pts,size):return None
 eyes=np.array([pts[[33,133]].mean(0),pts[[362,263]].mean(0)]);eye_distance=float(np.linalg.norm(eyes[0]-eyes[1]))
 dl=float(np.linalg.norm(pts[1]-pts[234]));dr=float(np.linalg.norm(pts[1]-pts[454]));yaw=abs(dl-dr)/max(dl+dr,1e-6)
 if yaw>0.30:return None
 return (eye_distance/size)*(1.0-yaw/0.30)


def orient_mesh_for_face(m,tex,material_textures=None,size=384,fallback_tex=None,fallback_materials=None):
 """Make a normal front render show an upright, frontal face, rotating m['v'] IN MEMORY if the DFF frame is turned.

 Some peds have the head lying on its side (294 wuzimu: up = lateral axis) or pitched forward (cj: up = forward
 axis). The model itself tells where 'up' is (body centre -> head centre), so only rotations that bring that
 direction to +axis0 are tried (the 4 turns about the vertical), and the most frontal detected face wins.
 The exported DFF is a byte copy of the source and is never modified. Returns the rotation index (0 = none) or None."""
 v0=np.asarray(m['v'],dtype=float)
 key=hashlib.blake2b(np.round(v0[:256],3).tobytes(),digest_size=12).digest()
 rotations=_proper_rotations()
 if key in _ORIENT_CACHE:
  idx=_ORIENT_CACHE[key]
  if idx is not None and idx>0:m['v']=v0@rotations[idx].T
  return idx
 head=np.asarray(m.get('head',np.zeros(len(v0),bool)),dtype=bool)
 up=None
 if head.sum()>20 and (~head).sum()>50:
  up=v0[head].mean(0)-v0[~head].mean(0);n=np.linalg.norm(up);up=up/n if n>1e-9 else None
 def _eval_with(idx,use_tex,use_mats):
  trial=dict(m);trial['v']=v0@rotations[idx].T
  try:
   view,_,_=render(trial,use_tex,size,0,use_mats);pts=landmarks_model(view)
  except Exception:return None
  return _face_frontal_score(pts,max(view.size))
 def evaluate(idx):
  sc=_eval_with(idx,tex,material_textures)
  if sc is None and fallback_tex is not None:
   sc=_eval_with(idx,fallback_tex,fallback_materials)
  return sc
 candidates=[i for i,R in enumerate(rotations) if up is None or float((R@up)[0])>0.85]
 if 0 not in candidates and up is not None and float(up[0])>0.7:candidates.insert(0,0)
 found=None
 if 0 in candidates:                                   # normal models: identity first and done
  if evaluate(0) is not None:found=0
 if found is None:
  scored=[(evaluate(i),i) for i in candidates if i!=0 or found is not None]
  scored=[(sc,i) for sc,i in scored if sc is not None]
  if scored:found=max(scored)[1]
 if found is None and up is not None:                  # up estimate unreliable: try everything else
  scored=[(evaluate(i),i) for i in range(len(rotations)) if i not in candidates]
  scored=[(sc,i) for sc,i in scored if sc is not None]
  if scored:found=max(scored)[1]
 _ORIENT_CACHE[key]=found
 if found is not None and found>0:m['v']=v0@rotations[found].T
 return found


def _extend_face_mask(m,face_ids,zbuf,target,core_mask,selected_texture,eye_distance,angle=0):
 """Extend the landmark oval over the same visible cheek/temple surface toward the ear.

 The extension follows rendered DFF triangles, selected material, view-facing
 normals and local depth continuity. A larger, still tapered budget is used for
 oblique views, where the visible side of the face projects outside the 2D oval.
 """
 size=core_mask.shape[0];tri=m['tri'];v=m['v'][tri]
 normal=np.cross(v[:,1]-v[:,0],v[:,2]-v[:,0]);length=np.linalg.norm(normal,axis=1)
 normal=normal/np.maximum(length[:,None],1e-8)
 radians=np.radians(angle);camera=np.array([0,np.cos(radians),-np.sin(radians)])
 frontness=np.abs(normal@camera)
 triangle_head=m['head'][tri].any(axis=1)
 if 'head_weight' in m and len(m['head_weight'])==len(m['v']):
  triangle_head&=(m['head_weight'][tri].max(axis=1)>=.20)
 if 'tri_texture' in m and selected_texture is not None:
  triangle_head&=(m['tri_texture']==selected_texture)
 triangle_head&=frontness>=(.12 if abs(angle)>1 else .08)
 visible=face_ids>=0;safe_ids=np.clip(face_ids,0,len(tri)-1)
 support=visible&triangle_head[safe_ids]
 expanded=core_mask.copy();eye_y=float(np.mean([target[[33,133],1].mean(),target[[362,263],1].mean()]));chin_y=float(target[152,1])
 top_y=eye_y-.48*eye_distance;bottom_y=chin_y-.16*eye_distance
 margin_factor=.52 if abs(angle)>1 else .30
 max_margin=int(np.clip(round(margin_factor*eye_distance),4,64));max_left=max_right=0
 for y in range(max(0,int(top_y)),min(size,int(bottom_y)+1)):
  xs=np.flatnonzero(core_mask[y]>0)
  if not len(xs):continue
  phase=(y-top_y)/max(bottom_y-top_y,1.0)
  taper=float(np.sin(np.pi*np.clip(phase,0,1))**.55)
  margin=int(round(max_margin*taper))
  if margin<1:continue
  left,right=int(xs[0]),int(xs[-1]);edge_depth_left=float(zbuf[y,left]);edge_depth_right=float(zbuf[y,right])
  for step in range(1,margin+1):
   x=left-step
   if x<0 or not support[y,x] or abs(float(zbuf[y,x])-edge_depth_left)>.055:break
   expanded[y,x]=255;max_left=max(max_left,step)
  for step in range(1,margin+1):
   x=right+step
   if x>=size or not support[y,x] or abs(float(zbuf[y,x])-edge_depth_right)>.055:break
   expanded[y,x]=255;max_right=max(max_right,step)
 extra=int(((expanded>0)&(core_mask==0)).sum())
 return expanded,{'sideExtensionPixels':extra,'sideExtensionMaxLeft':max_left,'sideExtensionMaxRight':max_right}

def _extrapolate_side_mapping(mapped,valid,core_mask,expanded_mask,source,source_landmarks):
 """Extrapolate a few lateral pixels, clamped to the source face contour.

 LinearNDInterpolator intentionally fills only the landmark hull. We extend its
 local horizontal mapping at side rows, then clamp samples to the source face
 boundary so an ear/background outside that boundary is never copied onto the
 target face.
 """
 needed=(expanded_mask>0)&~valid
 if not needed.any():return mapped,valid,0
 sh,sw=source.height,source.width;source_face=np.zeros((sh,sw),np.uint8)
 cv2.fillPoly(source_face,[np.round(source_landmarks[OVAL]).astype(np.int32)],255)
 contours,_=cv2.findContours(source_face,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
 if not contours:return mapped,valid,0
 contour=max(contours,key=cv2.contourArea).reshape(-1,2).astype(np.float32)
 boundary_tree=cKDTree(contour);inside_distance=cv2.distanceTransform(source_face,cv2.DIST_L2,5)
 face_center=source_landmarks[OVAL].mean(axis=0);source_eye=float(np.linalg.norm(source_landmarks[[33,133]].mean(axis=0)-source_landmarks[[362,263]].mean(axis=0)))
 inset=max(2.0,.04*source_eye);count=0
 for y in np.flatnonzero(needed.any(axis=1)):
  core_x=np.flatnonzero((core_mask[y]>0)&valid[y])
  if len(core_x)<4:continue
  need_x=np.flatnonzero(needed[y])
  for side in (0,1):
   edge=float(core_x[0] if side==0 else core_x[-1])+.5
   ext=need_x[need_x<edge] if side==0 else need_x[need_x>edge]
   if not len(ext):continue
   sample=core_x[:min(12,len(core_x))] if side==0 else core_x[-min(12,len(core_x)):]
   if len(sample)<4:continue
   sx=sample.astype(float)+.5;dx=sx-edge
   design=np.column_stack((dx,np.ones(len(dx))))
   coeff=np.linalg.lstsq(design,mapped[y,sample],rcond=None)[0]
   qx=ext.astype(float)+.5
   predicted=np.column_stack((qx-edge,np.ones(len(qx))))@coeff
   inside_photo=_in_photo(predicted[None,:,:],sw,sh)[0]
   if not inside_photo.any():continue
   if not inside_photo.all():ext=ext[inside_photo];predicted=predicted[inside_photo]
   predicted[:,0]=np.clip(predicted[:,0],0,sw-1);predicted[:,1]=np.clip(predicted[:,1],0,sh-1)
   ix=np.rint(predicted[:,0]).astype(int);iy=np.rint(predicted[:,1]).astype(int)
   near_edge=(source_face[iy,ix]==0)|(inside_distance[iy,ix]<inset)
   if near_edge.any():
    _,nearest=boundary_tree.query(predicted[near_edge],k=1);edge=contour[np.asarray(nearest,dtype=int)]
    inward=face_center-edge;length=np.linalg.norm(inward,axis=1,keepdims=True);inward=inward/np.maximum(length,1e-6)
    safe=edge+inward*inset;safe[:,0]=np.clip(safe[:,0],0,sw-1);safe[:,1]=np.clip(safe[:,1],0,sh-1)
    sx=np.rint(safe[:,0]).astype(int);sy=np.rint(safe[:,1]).astype(int)
    still_outside=source_face[sy,sx]==0
    if still_outside.any():safe[still_outside]=edge[still_outside]
    predicted[near_edge]=safe
   mapped[y,ext]=predicted;valid[y,ext]=True;count+=len(ext)
 return mapped,valid,count


def _ear_triangles(m,selected_texture=None):
 """Identify the small lateral/rear head surface that carries ogloc's ear UVs.

 GTA ped heads use x as vertical, y as front-to-back depth, and z as left-to-right.
 The ear shell sits in the lower-middle head band, at the lateral extremes and
 behind the forward cheek plane. Keeping the whole selected UV triangle intact
 prevents either side view from bleeding face pixels into the ear island.
 """
 tri=m['tri'];v=m['v'][tri];head_vertices=m['v'][m['head']]
 if len(head_vertices)<3:return np.zeros(len(tri),bool)
 lo=float(head_vertices[:,0].min());height=max(float(np.ptp(head_vertices[:,0])),1e-8)
 depth_mid=float(np.median(head_vertices[:,1]));depth_span=max(float(np.ptp(head_vertices[:,1])),1e-8)
 lateral_mid=float(np.median(head_vertices[:,2]));lateral_span=max(float(np.max(np.abs(head_vertices[:,2]-lateral_mid))),1e-8)
 center=v.mean(axis=1);height_ratio=(center[:,0]-lo)/height
 selected=np.ones(len(tri),bool)
 if selected_texture is not None and 'tri_texture' in m:selected&=m['tri_texture']==selected_texture
 head_tri=m['head'][tri].any(axis=1)
 if 'head_weight' in m and len(m['head_weight'])==len(m['v']):head_tri&=m['head_weight'][tri].max(axis=1)>=.20
 return (head_tri&selected&(height_ratio>=.18)&(height_ratio<=.47)&
  (np.abs(center[:,2]-lateral_mid)>=.70*lateral_span)&
  (center[:,1]<=depth_mid-.16*depth_span))


def _chin_extension_mask(m,face_ids,target,base_mask,selected_texture,eye_distance,angle=0):
 """Keep chin boundary clean on the jawline without bleeding dark chin shadows onto the neck."""
 extension=np.zeros_like(base_mask)
 return extension,{'chinExtensionPixels':0,'chinExtensionMaxDown':0}


def _extrapolate_chin_mapping(mapped,valid,core_mask,extension,target,eye_distance,angle,source_landmarks,source):
 """Continue the local face-to-source mapping a few pixels below the chin."""
 needed=(extension>0)&~valid
 if not needed.any():return mapped,valid,0
 size=core_mask.shape[0];yy,xx=np.mgrid[:size,:size];chin_x,chin_y=map(float,target[152]);d=float(eye_distance)
 shift=float(np.clip(-np.tan(np.radians(angle)*.5)*.56*d,-.18*d,.18*d));center_x=chin_x+shift
 fit=(core_mask>0)&valid&(yy>=chin_y-.22*d)&(yy<=chin_y-.015*d)&(np.abs(xx+.5-center_x)<=.27*d)
 if np.count_nonzero(fit)<20:
  fit=(core_mask>0)&valid&(yy>=chin_y-.30*d)&(yy<=chin_y)&(np.abs(xx+.5-chin_x)<=.38*d)
 if np.count_nonzero(fit)<8:return mapped,valid,0
 tx=xx[fit].astype(float)+.5;ty=yy[fit].astype(float)+.5
 design=np.column_stack((tx-center_x,ty-chin_y,np.ones(len(tx))))
 coeff=np.linalg.lstsq(design,mapped[fit],rcond=None)[0]
 ny,nx=np.nonzero(needed);ext_design=np.column_stack((nx.astype(float)+.5-center_x,ny.astype(float)+.5-chin_y,np.ones(len(nx))))
 predicted=ext_design@coeff
 sh,sw=source.height,source.width;src_chin=source_landmarks[152]
 if float(src_chin[1])>sh-3 or not (0<=float(src_chin[0])<=sw-1):return mapped,valid,0   # v24j: chin is outside the photo: nothing real to extend
 src_eye=float(np.linalg.norm(source_landmarks[[33,133]].mean(axis=0)-source_landmarks[[362,263]].mean(axis=0)))
 x_margin=.40*src_eye;y_low=max(0.0,float(src_chin[1])-.03*src_eye);y_high=min(float(sh-1),float(src_chin[1])+.08*src_eye)
 predicted[:,0]=np.clip(predicted[:,0],max(0,float(src_chin[0])-x_margin),min(float(sw-1),float(src_chin[0])+x_margin))
 predicted[:,1]=np.clip(predicted[:,1],y_low,y_high)
 mapped[ny,nx]=predicted;valid[ny,nx]=True
 return mapped,valid,int(len(nx))


def _prepare_face_view(m,tex,source,source_landmarks,selected_texture,material_textures,angle,feather,size=_DEFAULT_RENDER_SIZE,fallback_tex=None,fallback_materials=None):
 front,face_ids,zbuf=render(m,tex,size,angle,material_textures)
 cpu_pace(0.004)
 try:
  target=landmarks_model(front)
 except ValueError:
  if fallback_tex is None:raise
  fb_front,_,_=render(m,fallback_tex,size,angle,fallback_materials)
  cpu_pace(0.004)
  target=landmarks_model(fb_front)
 eyes=np.array([target[[33,133]].mean(0),target[[362,263]].mean(0)]);eye_distance=float(np.linalg.norm(eyes[0]-eyes[1]))
 min_eye_dist=max(18.0,30.0*size/512.0)
 if eye_distance<min_eye_dist or target[152,1]<eyes[:,1].mean():raise ValueError('اكتشاف وجه الموديل غير موثوق')
 x0=max(0,int(np.floor(target[:,0].min()))-2);x1=min(size,int(np.ceil(target[:,0].max()))+3)
 y0=max(0,int(np.floor(target[:,1].min()))-2);y1=min(size,int(np.ceil(target[:,1].max()))+3)
 mapped=np.full((size,size,2),np.nan,dtype=float)
 if x1>x0 and y1>y0:
  by,bx=np.mgrid[y0:y1,x0:x1];pixels=np.stack([bx.ravel()+.5,by.ravel()+.5],1)
  interp=LinearNDInterpolator(target,source_landmarks,fill_value=np.nan)
  cpu_pace()
  mapped[y0:y1,x0:x1]=interp(pixels).reshape(y1-y0,x1-x0,2)
  cpu_pace()
 valid=np.isfinite(mapped).all(axis=2)
 # v24j: a tightly cropped photo has landmarks OUTSIDE the image. Those texels map to coordinates
 # beyond the border; bilinear() clamps them, which smeared the last (often dark) pixel column over a wide
 # band of the face (black bars at the temples). Source texels outside the photo carry no data: drop them.
 sh_,sw_=source.height,source.width
 inb=_in_photo(mapped,sw_,sh_);dropped_oob=int((valid&~inb).sum());valid&=inb
 core=np.zeros((size,size),np.uint8);cv2.fillPoly(core,[np.round(target[OVAL]).astype(np.int32)],255)
 side_mask,coverage=_extend_face_mask(m,face_ids,zbuf,target,core,selected_texture,eye_distance,angle)
 chin_extension,chin_coverage=_chin_extension_mask(m,face_ids,target,side_mask,selected_texture,eye_distance,angle)
 mapped,valid,side_extrapolated=_extrapolate_side_mapping(mapped,valid,core,side_mask,source,source_landmarks)
 cpu_pace()
 mapped,valid,chin_extrapolated=_extrapolate_chin_mapping(mapped,valid,core,chin_extension,target,eye_distance,angle,source_landmarks,source)
 face_mask=np.maximum(side_mask,chin_extension)
 source_rgba=np.array(source.convert('RGBA'));warped=np.zeros((size,size,4),float);warped[valid]=bilinear(source_rgba,mapped[valid])
 cpu_pace()
 distance=cv2.distanceTransform(face_mask,cv2.DIST_L2,5)
 alpha_distance=cv2.distanceTransform(((face_mask>0)&valid).astype(np.uint8),cv2.DIST_L2,5) if dropped_oob else distance
 # v24k: the upper boundary (forehead -> hairline) used the same short feather as the sides, which left a hard
 # pale rim of photo-forehead over the model's hair once the hair colour differs. Widen the feather smoothly
 # toward the forehead top (x2.4 at the top, 1x from eye level down) so the face dissolves into the hair.
 brow_y=float(eyes[:,1].mean());top_y=float(target[10,1]);yy_f=np.arange(size,dtype=np.float32)[:,None]
 t_top=np.clip((brow_y-yy_f)/max(brow_y-top_y,1.0),0,1);t_top=t_top*t_top*(3-2*t_top)
 feather_map=max(feather,1)*(1.0+1.4*t_top)
 alpha=np.clip(alpha_distance/feather_map,0,1);alpha=alpha*alpha*(3-2*alpha);alpha*=valid;alpha*=warped[:,:,3]/255
 cpu_pace()
 return {'angle':angle,'image':front,'faceIds':face_ids,'zbuf':zbuf,'target':target,'eyes':eyes,'eyeDistance':eye_distance,'core':core,'mask':face_mask,'sideMask':side_mask,'chinExtension':chin_extension,'valid':valid,'distance':distance,'warped':warped,'alpha':alpha,'coverage':coverage,'chinCoverage':chin_coverage,'extrapolated':int(side_extrapolated),'chinExtrapolated':int(chin_extrapolated),'droppedOutsidePhoto':dropped_oob}

def automatic(m,tex,source,strength=1,color_strength=.8,feather=12,selected_texture=None,material_textures=None,fallback_tex=None,fallback_materials=None):
 size=_DEFAULT_RENDER_SIZE
 src=landmarks(source)
 cpu_pace()
 primary=_prepare_face_view(m,tex,source,src,selected_texture,material_textures,0,feather,size=size,fallback_tex=fallback_tex,fallback_materials=fallback_materials)
 views=[primary];skipped=[]
 # Frontal projection alone cannot reach the side-facing cheek/temple UVs. Bake
 # matching +/-35 degree views, where those DFF surfaces are actually visible.
 for angle in (-35,35):
  cpu_pace(0.004)
  try:views.append(_prepare_face_view(m,tex,source,src,selected_texture,material_textures,angle,feather,size=size,fallback_tex=fallback_tex,fallback_materials=fallback_materials))
  except ValueError:skipped.append(angle)
 yy,xx=np.mgrid[:size,:size];eyes=primary['eyes'];target=primary['target'];distance=primary['distance'];valid=primary['valid'];warped=primary['warped']
 pad_top=int(round(15*size/512.0));pad_bot=int(round(20*size/512.0))
 region=(distance>feather)&valid&(yy>eyes[:,1].mean()+pad_top)&(yy<target[152,1]-pad_bot)
 if region.sum()<50:region=(distance>feather)&valid
 old=np.array(primary['image']).astype(float);delta=np.median(old[region,:3],0)-np.median(warped[region,:3],0)
 for view in views:view['warped'][:,:,:3]=np.clip(view['warped'][:,:,:3]+delta*color_strength,0,255)
 # Each UV texel receives the projection that best sees its surface orientation.
 # This keeps the frontal landmarks on the front while extending the side views
 # over the lateral cheek/temple, with smooth overlap at their boundary.
 w,h=tex.size;uv=m['uv']*np.array([w,h]);tri=m['tri'];v=m['v'][tri]
 ear_triangles=_ear_triangles(m,selected_texture);ear_uv_mask=np.zeros((h,w),bool)
 for i in np.flatnonzero(ear_triangles):
  region=raster_tri_repeat(uv[tri[i]],w,h)
  if region is not None:ear_uv_mask[region[0],region[1]]=True
 raw_normals=np.cross(v[:,1]-v[:,0],v[:,2]-v[:,0]);normals=raw_normals/np.maximum(np.linalg.norm(raw_normals,axis=1,keepdims=True),1e-8)
 ny=np.abs(normals[:,1]);head_weight=m.get('head_weight')
 # v24: smooth per-vertex normals (area-weighted). A per-triangle orientation weight made the
 # blend jump at every triangle edge, which showed up as sharp rectangular colour patches
 # on the temples/cheeks. Interpolating a per-vertex weight across each triangle removes them.
 vertex_normals=np.zeros_like(m['v'],dtype=float)
 for k in range(3):np.add.at(vertex_normals,tri[:,k],raw_normals)
 vertex_normals/=np.maximum(np.linalg.norm(vertex_normals,axis=1,keepdims=True),1e-8);vny=np.abs(vertex_normals[:,1])
 acc_color=np.zeros((h,w,3),float);acc_alpha=np.zeros((h,w),float);acc_active=np.zeros((h,w),float);side_active=np.zeros((h,w),float);chin_uv_mask=np.zeros((h,w),bool);used_triangles=set()
 head_uv_cache={}
 for view in views:
  cpu_pace(0.004)
  angle=view['angle'];camera=np.array([0,np.cos(np.radians(angle)),-np.sin(np.radians(angle))])
  pos,dep,_=projection(m,size,angle)
  if angle==0:orientation=np.clip((ny-.10)/.62,0,1);vertex_orientation=np.clip((vny-.10)/.62,0,1);view_weight=1.0
  else:
   orientation=np.clip((.92-ny)/.52,0,1)*np.clip((np.abs(normals@camera)-.08)/.45,0,1);view_weight=.42
   vertex_orientation=np.clip((.92-vny)/.52,0,1)*np.clip((np.abs(vertex_normals@camera)-.08)/.45,0,1)
  # Reuse the exact visibility/depth buffer used to detect landmarks in this yaw.
  face_ids=view['faceIds'];zbuf=view['zbuf']
  baked_tris=0
  for i,t in enumerate(tri):
   orient=max(float(orientation[i]),float(vertex_orientation[t].max()))
   if orient<.02 or not m['head'][t].any() or ear_triangles[i]:continue
   if selected_texture is not None and 'tri_texture' in m and m['tri_texture'][i]!=selected_texture:continue
   r=head_uv_cache.get(i)
   if r is None and i not in head_uv_cache:
    r=raster_tri_repeat(uv[t],w,h);head_uv_cache[i]=r
   if r is None:continue
   oy,ox,b=r;screen=b@pos[t];z=b@dep[t];sx=np.clip(screen[:,0].astype(int),0,size-1);sy=np.clip(screen[:,1].astype(int),0,size-1)
   seen=(screen[:,0]>=0)&(screen[:,0]<size)&(screen[:,1]>=0)&(screen[:,1]<size)&(np.abs(z-zbuf[sy,sx])<.008)
   if head_weight is not None and len(head_weight)==len(m['v']):seen&=(b@head_weight[t])>=.20
   oy,ox,screen,b=oy[seen],ox[seen],screen[seen],b[seen]
   if not len(oy):continue
   rgba=bilinear(view['warped'],screen-.5);a=bilinear(view['alpha'][:,:,None],screen-.5)[:,0]
   chin_flags=bilinear((view['chinExtension'].astype(float)/255)[:,:,None],screen-.5)[:,0]
   keep=a>.001;oy,ox,rgba,a,chin_flags=oy[keep],ox[keep],rgba[keep],a[keep],chin_flags[keep]
   if not len(oy):continue
   texel_orient=np.clip(b[keep]@vertex_orientation[t],0,1)
   used_triangles.add(i);weight=view_weight*np.maximum(texel_orient,.0)
   good=weight>.004
   if not good.all():
    oy,ox,rgba,a,chin_flags,weight=oy[good],ox[good],rgba[good],a[good],chin_flags[good],weight[good]
    if not len(oy):continue
   baked_tris+=1
   np.add.at(acc_color,(oy,ox),rgba[:,:3]*(a*weight)[:,None]);np.add.at(acc_alpha,(oy,ox),a*weight);np.add.at(acc_active,(oy,ox),weight)
   chin_keep=chin_flags>.01
   if chin_keep.any():np.logical_or.at(chin_uv_mask,(oy[chin_keep],ox[chin_keep]),True)
   if angle!=0:np.add.at(side_active,(oy,ox),weight)
   if baked_tris%4==0:cpu_pace()
 cpu_pace()
 body_uv_mask=np.zeros((h,w),bool)
 for bi,t in enumerate(tri):
  if m['head'][t].any():continue
  # v24d: only triangles that use THIS texture may protect its UV space. Triangles of another
  # material (watch, glasses, ...) have unrelated, often tiling, UVs and used to cover the whole
  # atlas, which "protected" the face itself and aborted the export (skin 12 / bfyri).
  if selected_texture is not None and 'tri_texture' in m and m['tri_texture'][bi]!=selected_texture:continue
  region=raster_tri_repeat(uv[t],w,h)
  if region is not None:body_uv_mask[region[0],region[1]]=True
  if bi%40==0:cpu_pace()
 cpu_pace()
 protected_uv_mask=body_uv_mask|ear_uv_mask
 # Seal up to 4px UV-mirror border seam at x=w-4..w-1 / x=0..3 so bilinear_repeat never blends dark/unfilled edge texels down the center of the face.
 if w>=10:
  for dst_x,src_x in ((w-4,w-5),(w-3,w-4),(w-2,w-3),(w-1,w-2),(3,4),(2,3),(1,2),(0,1)):
   dst_cov=acc_alpha[:,dst_x]/np.maximum(acc_active[:,dst_x],1e-9)
   src_cov=acc_alpha[:,src_x]/np.maximum(acc_active[:,src_x],1e-9)
   fill=(acc_alpha[:,src_x]>0)&~protected_uv_mask[:,dst_x]&((acc_alpha[:,dst_x]<=0)|(dst_cov<0.72*src_cov))
   if fill.any():
    acc_color[fill,dst_x]=acc_color[fill,src_x]
    acc_alpha[fill,dst_x]=acc_alpha[fill,src_x]
    acc_active[fill,dst_x]=acc_active[fill,src_x]
 original=np.array(tex.convert('RGBA'));out=original.copy();ok=(acc_alpha>0)&~protected_uv_mask;blend=np.zeros((h,w));blend[ok]=np.clip(acc_alpha[ok]/np.maximum(acc_active[ok],1e-9),0,1)
 colors=np.zeros((h,w,3),float);colors[ok]=acc_color[ok]/acc_alpha[ok,None]
 out[ok,:3]=np.round(out[ok,:3]*(1-blend[ok,None])+colors[ok]*blend[ok,None]).clip(0,255).astype(np.uint8)
 # Body and ear UV islands remain byte-identical even where the atlas repeats them.
 result=Image.fromarray(out);debug=Image.fromarray(np.uint8(np.clip(warped,0,255)));coverage=primary['coverage'];changed_uv=np.any(out!=original,axis=2)
 extra_mapped=int((((primary['sideMask']>0)&(primary['core']==0))&primary['valid']).sum());side_ext=sum(v['coverage']['sideExtensionPixels'] for v in views if v['angle']!=0)
 side_pct=100*coverage['sideExtensionPixels']/max(int((primary['core']>0).sum()),1)
 stats={'landmarks':468,'headTriangles':len(used_triangles),'changedPixels':int(changed_uv.sum()),'dimensions':[w,h],'eyeDistance':round(float(primary['eyeDistance']),1),'outsideMaskChanges':int(np.any(out[~ok]!=original[~ok],axis=1).sum()),**coverage,'sideExtensionMappedPixels':extra_mapped,'sideExtensionPercent':round(float(side_pct),1),'extrapolatedPixels':int(sum(v['extrapolated'] for v in views)),'sideViewExtensionPixels':int(side_ext),'sideUvPixels':int(((side_active>0)&~protected_uv_mask).sum()),'earTriangleCount':int(ear_triangles.sum()),'earUVProtectedPixels':int(ear_uv_mask.sum()),'earUVChangedPixels':int(changed_uv[ear_uv_mask].sum()),'chinExtensionMappedScreenPixels':int(sum(v['chinCoverage']['chinExtensionPixels'] for v in views)),'chinExtensionExtrapolatedPixels':int(sum(v['chinExtrapolated'] for v in views)),'chinExtensionMappedUVPixels':int(chin_uv_mask.sum()),'chinExtensionChangedUVPixels':int((chin_uv_mask&changed_uv).sum()),'viewAngles':[int(v['angle']) for v in views],'skippedSideViews':skipped}
 if stats['changedPixels']<10:raise ValueError('لم تُوجد رقعة وجه صالحة للدمج في UV. أوقفت التصدير.')
 return result,primary['image'],debug,stats,blend

def native_chunks(data):
 import struct
 if len(data)<12:raise ValueError('TXD ناقص')
 typ,size,ver=struct.unpack_from('<III',data,0)
 if typ!=22 or size+12>len(data):raise ValueError('TXD dictionary غير صالح')
 chunks=[];pos=12;end=size+12
 while pos<end:
  if pos+12>end:raise ValueError('TXD chunk ناقص')
  kind,length,v=struct.unpack_from('<III',data,pos);stop=pos+12+length
  if stop>end:raise ValueError('TXD chunk size غير صالح')
  if kind==21:chunks.append((pos,stop))
  pos=stop
 return chunks

def downscale_texture_max_size(image,max_side=512):
 """Downscale an oversized texture cleanly so both width and height are at most `max_side`."""
 rgba=image.convert('RGBA')
 w,h=rgba.size
 if w<=max_side and h<=max_side:
  return rgba
 scale=min(max_side/w,max_side/h)
 tw=max(1,int(round(w*scale)))
 th=max(1,int(round(h*scale)))
 arr=np.asarray(rgba,dtype=np.uint8)
 if arr[...,3].min()<250:
  rgb_f=arr[...,:3].astype(np.float32)
  a_f=(arr[...,3:4].astype(np.float32))/255.0
  premul=Image.fromarray(np.clip(rgb_f*a_f,0.0,255.0).round().astype(np.uint8),mode='RGB').resize((tw,th),Image.Resampling.LANCZOS)
  alpha_im=Image.fromarray(arr[...,3],mode='L').resize((tw,th),Image.Resampling.LANCZOS)
  p_arr=np.asarray(premul,dtype=np.float32)
  a_out=np.asarray(alpha_im,dtype=np.float32)[...,None]/255.0
  safe_a=np.maximum(a_out,1e-4)
  unpremul=np.where(a_out>0.01,np.clip(p_arr/safe_a,0.0,255.0),0.0)
  out_img=Image.fromarray(np.dstack((unpremul.round().astype(np.uint8),np.asarray(alpha_im,dtype=np.uint8))),mode='RGBA')
 else:
  out_img=rgba.resize((tw,th),Image.Resampling.LANCZOS)
 cpu_pace()
 return out_img


def upscale_texture_min_size(image,min_side=512):
 """Upscale a low-res texture cleanly so both width and height are at least `min_side`."""
 rgba=image.convert('RGBA')
 w,h=rgba.size
 if w>=min_side and h>=min_side:
  return rgba
 tw=max(min_side,w)
 th=max(min_side,h)
 arr=np.asarray(rgba,dtype=np.uint8)
 rgb=arr[...,:3]
 alpha=arr[...,3]
 up_rgb=cv2.resize(rgb,(tw,th),interpolation=cv2.INTER_LANCZOS4)
 cpu_pace()
 # Gentle edge-preserving pass removes DXT/nearest blockiness from 128x256 sources without blurring edges.
 smooth=cv2.bilateralFilter(up_rgb,5,16,16)
 blur=cv2.GaussianBlur(smooth,(0,0),0.9)
 crisp=np.clip(smooth.astype(np.float32)*1.16-blur.astype(np.float32)*0.16,0.0,255.0).round().astype(np.uint8)
 if np.all(alpha==255):
  up_a=np.full((th,tw),255,dtype=np.uint8)
 else:
  up_a=cv2.resize(alpha,(tw,th),interpolation=cv2.INTER_LINEAR)
 cpu_pace()
 return Image.fromarray(np.dstack((crisp,up_a)),mode='RGBA')


def patch_txd(original,result,texture_index=0):
 # Replace ONLY the selected native struct, preserving other native chunks byte-for-byte.
 import struct,copy
 from collections import namedtuple
 t=txd();t.load_memory(original);chunks=native_chunks(original)
 if len(chunks)!=len(t.native_textures) or not 0<=texture_index<len(chunks):raise ValueError('رقم خامة TXD غير صالح')
 x=copy.deepcopy(t.native_textures[texture_index])
 if int(x.platform_id) not in (8,9):raise ValueError('تصدير الخامة المحدّدة متاح لـPC D3D8/9 فقط؛ استعمل PNG')
 rw,rh=result.size
 if rw<1 or rh<1 or rw*rh>2_000_000:raise ValueError('Texture dimensions out of supported range')
 x.width=int(rw);x.height=int(rh)
 x.platform_id=9;x.depth=32;x.d3d_format=21;x.raster_format_flags=0x500|(0x8000 if x.num_levels>1 else 0);x.raster_type=4;x.palette=b''
 Props=namedtuple('PlatformProperties','alpha cube_texture auto_mipmaps compressed')
 x.platform_properties=Props(True,False,False,False)
 if not 1<=x.num_levels<=16:raise ValueError('عدد mipmaps غير مدعوم')
 if x.num_levels>1:
  max_levels=int(np.floor(np.log2(max(1,min(x.width,x.height)))))+1
  x.num_levels=max(1,min(x.num_levels,max_levels))
 x.pixels=[np.array(result.resize((max(1,x.width>>level),max(1,x.height>>level)),Image.Resampling.LANCZOS).convert('RGBA'))[:,:,[2,1,0,3]].tobytes() for level in range(x.num_levels)]
 start,stop=chunks[texture_index];native=original[start:stop];pos=12;replaced=False
 while pos<len(native):
  kind,length,version=struct.unpack_from('<III',native,pos);end=pos+12+length
  if end>len(native):raise ValueError('Native chunk غير صالح')
  if kind==1:
   payload=x.to_mem();new=native[:pos]+struct.pack('<III',kind,len(payload),version)+payload+native[end:];new=new[:4]+struct.pack('<I',len(new)-12)+new[8:];replaced=True;break
  pos=end
 if not replaced:raise ValueError('Native struct مفقود')
 out=original[:start]+new+original[stop:];out=out[:4]+struct.pack('<I',struct.unpack_from('<I',original,4)[0]+len(new)-(stop-start))+out[8:]
 check=txd();check.load_memory(out);after=native_chunks(out)
 if len(check.native_textures)!=len(t.native_textures):raise ValueError('Texture count changed')
 for i,(a,b)in enumerate(chunks):
  if i!=texture_index:
   c,d=after[i]
   if original[a:b]!=out[c:d]:raise ValueError('خامة أخرى تغيّرت؛ أوقفت التصدير')
 newx=check.native_textures[texture_index];decoded=np.array(Image.frombytes('RGBA',(newx.width,newx.height),bytes(newx.to_rgba())))
 if not np.array_equal(decoded,np.array(result.convert('RGBA'))):raise ValueError('TXD round-trip validation failed')
 return out


# ============================================================================
# Invisible LSB Steganography Watermark (zg08. Anti-Theft Digital Fingerprint)
# ============================================================================
import hmac,struct,zlib
from datetime import datetime,timezone

WATERMARK_MAGIC=b'ZG08WM1\x00'
_WATERMARK_DEFAULT_SECRET='zg08.koli-v4-stego-key'


def _watermark_secret()->bytes:
 secret=os.getenv('WATERMARK_SECRET','').strip() or _WATERMARK_DEFAULT_SECRET
 return secret.encode('utf-8')


def _sign_watermark_fields(payload:dict)->str:
 msg='|'.join([
  str(payload.get('dev','')),
  str(payload.get('srv','')),
  str(payload.get('inv','')),
  str(payload.get('uid','')),
  str(payload.get('gid','')),
  str(payload.get('op','')),
  str(payload.get('skin','')),
  str(payload.get('ts','')),
 ]).encode('utf-8')
 return hmac.new(_watermark_secret(),msg,hashlib.sha256).hexdigest()[:12]


def build_watermark_payload(
 *,
 user_id:int|str='unknown',
 username:str='',
 server_name:str='',
 server_invite:str='',
 guild_id:int|str='',
 operation:str='face_atelier',
 skin_id:int|None=None,
 timestamp:str|None=None,
)->dict:
 srv=(server_name or os.getenv('WATERMARK_SERVER_NAME','').strip() or 'ProFashion Studio')[:48]
 inv=(server_invite or os.getenv('WATERMARK_SERVER_INVITE','').strip() or '')[:96]
 ts=timestamp or datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
 payload={
  'dev':'zg08.',
  'srv':srv,
  'inv':inv,
  'uid':str(user_id),
  'user':(username or '')[:32],
  'gid':str(guild_id) if guild_id not in (None,'') else '',
  'op':(operation or 'atelier')[:20],
  'skin':int(skin_id) if (skin_id is not None and str(skin_id).strip().lstrip('-').isdigit()) else None,
  'ts':ts,
 }
 payload['sig']=_sign_watermark_fields(payload)
 return payload


def encode_watermark_packet(meta:dict|None=None)->bytes:
 m=dict(meta or {})
 if 'sig' not in m or m.get('dev')!='zg08.':
  m=build_watermark_payload(
   user_id=m.get('user_id',m.get('uid','unknown')),
   username=m.get('username',m.get('user','')),
   server_name=m.get('server_name',m.get('srv','')),
   server_invite=m.get('server_invite',m.get('inv','')),
   guild_id=m.get('guild_id',m.get('gid','')),
   operation=m.get('operation',m.get('op','face_atelier')),
   skin_id=m.get('skin_id',m.get('skin')),
   timestamp=m.get('timestamp',m.get('ts')),
  )
 raw=json.dumps(m,ensure_ascii=False,separators=(',',':')).encode('utf-8')
 if len(raw)>65000:
  raise ValueError('Watermark payload too large')
 crc=zlib.crc32(raw)&0xFFFFFFFF
 return WATERMARK_MAGIC+struct.pack('>HI',len(raw),crc)+raw


def _decode_packet_at_bytes(raw_bytes:bytes)->dict|None:
 idx=raw_bytes.find(WATERMARK_MAGIC)
 while idx!=-1:
  if idx+14<=len(raw_bytes):
   length,expected_crc=struct.unpack('>HI',raw_bytes[idx+8:idx+14])
   end=idx+14+length
   if 0<length<=4096 and end<=len(raw_bytes):
    body=raw_bytes[idx+14:end]
    if (zlib.crc32(body)&0xFFFFFFFF)==expected_crc:
     try:
      data=json.loads(body.decode('utf-8'))
      if isinstance(data,dict) and data.get('dev')=='zg08.':
       expected_sig=_sign_watermark_fields(data)
       data['_verified']=bool(hmac.compare_digest(str(data.get('sig','')),expected_sig))
       return data
     except Exception:
      pass
  idx=raw_bytes.find(WATERMARK_MAGIC,idx+1)
 return None


def embed_invisible_watermark(
 image:Image.Image,
 meta:dict|None=None,
 *,
 max_copies:int|None=None,
 tile_size:int=64,
)->Image.Image:
 """Inject an invisible LSB digital watermark into the Blue channel of an RGB/RGBA/P image.

 - Only the least significant bit of the Blue channel is modified (max delta +-1/255),
   preserving visual appearance and Alpha transparency completely.
 - For Palette ('P') images, quantizes into 128 paired colors differing by Blue LSB so
   8-bit PNG size stays compact while RGB extraction works identically.
 - Embeds a fast linear header copy at pixel 0 plus redundant 64x64 tiled copies across
   the remainder of the image so even arbitrary rectangular crops preserve the signature.
 """
 packet=encode_watermark_packet(meta)
 bits=np.unpackbits(np.frombuffer(packet,dtype=np.uint8))
 nbits=len(bits)

 if image.mode=='P':
  rgb=image.convert('RGB')
  q=rgb.quantize(colors=128,method=Image.Quantize.FASTOCTREE,dither=Image.Dither.NONE)
  pal=np.array((q.getpalette() or [])[:128*3],dtype=np.uint8)
  if len(pal)<128*3:
   pal=np.pad(pal,(0,128*3-len(pal)))
  pal=pal.reshape(128,3)
  new_pal=np.zeros((256,3),dtype=np.uint8)
  new_pal[0::2]=pal
  new_pal[1::2]=pal
  new_pal[0::2,2]&=0xFE
  new_pal[1::2,2]|=0x01
  idx_arr=np.array(q,dtype=np.uint8)
  flat=(idx_arr.reshape(-1)*2).astype(np.uint8)
  total=len(flat)
  if total>=nbits:
   copies=max_copies if max_copies is not None else max(1,total//nbits)
   if copies==1:
    flat[:nbits]=(flat[:nbits]&0xFE)|bits
   else:
    step=max(nbits,total//copies)
    for start in range(0,total-nbits+1,step):
     flat[start:start+nbits]=(flat[start:start+nbits]&0xFE)|bits
  out_q=Image.fromarray(flat.reshape(idx_arr.shape),mode='P')
  out_q.putpalette(new_pal.reshape(-1).tolist())
  return out_q

 orig_mode=image.mode
 work_mode='RGBA' if orig_mode in ('RGBA','LA','PA') or 'A' in orig_mode else 'RGB'
 arr=np.array(image.convert(work_mode),dtype=np.uint8).copy()
 h,w=arr.shape[:2]
 blue_flat=arr[:,:,2].reshape(-1)
 total=len(blue_flat)
 if total<nbits:
  return image

 # Always embed one linear copy right at pixel (0,0) for O(1) instant extraction.
 if max_copies is not None:
  if max_copies<=1:
   blue_flat[:nbits]=(blue_flat[:nbits]&0xFE)|bits
  else:
   step=max(nbits,total//max_copies)
   for start in range(0,total-nbits+1,step):
    blue_flat[start:start+nbits]=(blue_flat[start:start+nbits]&0xFE)|bits
 else:
  blue_flat[:nbits]=(blue_flat[:nbits]&0xFE)|bits
  header_rows=int(np.ceil(nbits/max(w,1)))
  # Tile redundant 64x64 blocks across the rest of the image for crop resilience.
  if tile_size>=32 and h-header_rows>=tile_size and w>=tile_size and tile_size*tile_size>=nbits:
   blue_2d=arr[:,:,2]
   for y0 in range(header_rows,h-tile_size+1,tile_size):
    for x0 in range(0,w-tile_size+1,tile_size):
     blk=blue_2d[y0:y0+tile_size,x0:x0+tile_size].copy().reshape(-1)
     blk[:nbits]=(blk[:nbits]&0xFE)|bits
     blue_2d[y0:y0+tile_size,x0:x0+tile_size]=blk.reshape(tile_size,tile_size)
  else:
   for start in range(nbits,total-nbits+1,nbits):
    blue_flat[start:start+nbits]=(blue_flat[start:start+nbits]&0xFE)|bits

 cpu_pace()
 out_img=Image.fromarray(arr,mode=work_mode)
 return out_img if orig_mode==work_mode else out_img.convert(orig_mode) if orig_mode in ('RGB','RGBA') else out_img


def embed_invisible_watermark_palette(image:Image.Image,meta:dict|None=None)->Image.Image:
 """Quantize RGB/RGBA cleanly with FASTOCTREE and pair ONLY the colors present in the 1-copy LSB header.
 Preserves ~200+ clean adaptive colors (zero dithering speckle) while keeping PNG-8 compact."""
 packet=encode_watermark_packet(meta)
 bits=np.unpackbits(np.frombuffer(packet,dtype=np.uint8))
 nbits=len(bits)
 src=image.convert('RGBA') if 'A' in image.getbands() else image.convert('RGB')
 q=src.quantize(colors=208,method=Image.Quantize.FASTOCTREE,dither=Image.Dither.NONE)
 idx_arr=np.array(q,dtype=np.uint8)
 flat=idx_arr.reshape(-1)
 if len(flat)<nbits:
  return q
 header_colors=np.unique(flat[:nbits])
 used_colors=np.unique(flat)
 if len(used_colors)+len(header_colors)>256:
  budget=max(128,256-len(header_colors)-4)
  q=src.quantize(colors=budget,method=Image.Quantize.FASTOCTREE,dither=Image.Dither.NONE)
  idx_arr=np.array(q,dtype=np.uint8)
  flat=idx_arr.reshape(-1)
  header_colors=np.unique(flat[:nbits])
  used_colors=np.unique(flat)

 pal_raw=np.array((q.getpalette() or [])[:256*3],dtype=np.uint8)
 if len(pal_raw)<256*3:
  pal_raw=np.pad(pal_raw,(0,256*3-len(pal_raw)))
 pal_raw=pal_raw.reshape(256,3)
 trans_info=q.info.get('transparency')
 has_trans=isinstance(trans_info,bytes)

 header_set=set(header_colors.tolist())
 new_pal=np.zeros((256,3),dtype=np.uint8)
 new_trans=bytearray([255]*256) if has_trans else None
 remap_even={}
 remap_odd={}
 slot=0
 for c in sorted(header_set):
  if slot+1>=256:break
  c0=pal_raw[c].copy();c0[2]&=0xFE
  c1=pal_raw[c].copy();c1[2]|=0x01
  new_pal[slot]=c0;new_pal[slot+1]=c1
  if new_trans is not None and c<len(trans_info):
   new_trans[slot]=trans_info[c];new_trans[slot+1]=trans_info[c]
  remap_even[c]=slot;remap_odd[c]=slot+1
  slot+=2
 for c in used_colors.tolist():
  if c in header_set:continue
  if slot>=256:break
  new_pal[slot]=pal_raw[c]
  if new_trans is not None and c<len(trans_info):
   new_trans[slot]=trans_info[c]
  remap_even[c]=slot
  slot+=1

 if len(remap_even)<len(used_colors):
  return embed_invisible_watermark(src.convert('RGB'),meta,max_copies=1) if src.mode!='P' else q

 lut_even=np.zeros(256,dtype=np.uint8)
 for k,v in remap_even.items():lut_even[k]=v
 out_flat=lut_even[flat]
 for pos in range(nbits):
  if bits[pos]:
   out_flat[pos]=remap_odd.get(int(flat[pos]),out_flat[pos])
 out=Image.fromarray(out_flat.reshape(idx_arr.shape),mode='P')
 out.putpalette(new_pal.reshape(-1).tolist())
 if new_trans is not None:
  out.info['transparency']=bytes(new_trans[:slot])
 return out


def extract_invisible_watermark(image:Image.Image,tile_size:int=64)->dict|None:
 """Extract and verify the hidden LSB watermark from a PIL Image."""
 arr=np.array(image.convert('RGB'),dtype=np.uint8)
 b_lsb=(arr[:,:,2]&1).astype(np.uint8)
 flat_bits=b_lsb.reshape(-1)

 # 1) Fast linear scan across all 8 bit alignments (handles intact PNGs, TXDs, and vertical crops).
 for shift in range(8):
  usable=(len(flat_bits)-shift)//8*8
  if usable<14*8:continue
  raw=np.packbits(flat_bits[shift:shift+usable]).tobytes()
  found=_decode_packet_at_bytes(raw)
  if found is not None:
   found['_method']='linear'
   return found

 # 2) Horizontal+vertical crop-resilient 2D search for the 64-bit WATERMARK_MAGIC header.
 h,w=b_lsb.shape
 if h>=tile_size and w>=64:
  magic_bits=np.unpackbits(np.frombuffer(WATERMARK_MAGIC,dtype=np.uint8))
  match=np.ones((h,w-63),dtype=bool)
  for i in range(64):
   match&=(b_lsb[:,i:w-63+i]==magic_bits[i])
   if not match.any():break
  if match.any():
   ys,xs=np.nonzero(match)
   for y0,x0 in zip(ys.tolist(),xs.tolist()):
    if y0+tile_size<=h and x0+tile_size<=w:
     blk=b_lsb[y0:y0+tile_size,x0:x0+tile_size].reshape(-1)
     raw=np.packbits(blk[:(len(blk)//8)*8]).tobytes()
     found=_decode_packet_at_bytes(raw)
     if found is not None:
      found['_method']=f'tile({x0},{y0})'
      return found
 return None


def extract_invisible_watermark_from_bytes(data:bytes,filename:str='')->dict|None:
 """Extract hidden LSB watermark from raw image bytes OR a .txd dictionary."""
 if filename.lower().endswith('.txd'):
  t=txd();t.load_memory(data)
  for idx,tex in enumerate(t.native_textures):
   rgba=tex.to_rgba()
   if rgba is None:continue
   im=Image.frombytes('RGBA',(tex.width,tex.height),bytes(rgba))
   found=extract_invisible_watermark(im)
   if found is not None:
    found['_source_texture']=f'{tex.name} (#{idx})'
    return found
  return None
 with Image.open(io.BytesIO(data)) as opened:
  opened.load()
  return extract_invisible_watermark(opened)


def extract_invisible_watermark_from_file(path:str|Path)->dict|None:
 """Extract hidden LSB watermark from an image file (.png/.webp/.bmp) or .txd file."""
 p=Path(path)
 return extract_invisible_watermark_from_bytes(p.read_bytes(),p.name)

