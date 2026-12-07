"""Geospatial feature model: coordinate projection and route compactness (not pretrained GeoFM)."""
import math
from PIL import Image, ImageDraw

COLORS=['#2B70C9','#C56B1A','#008B79','#AB4B9C','#6963BD','#D34242']
def report(p,routes,path):
    nodes=p['nodes']; lat0=nodes[0]['lat']; xy=[((x['lon']-nodes[0]['lon'])*111*math.cos(math.radians(lat0)),(x['lat']-lat0)*111) for x in nodes]
    xs,ys=zip(*xy); scale=min(660/max(max(xs)-min(xs),.01),400/max(max(ys)-min(ys),.01)); pts=[(70+(x-min(xs))*scale,480-(y-min(ys))*scale) for x,y in xy]
    img=Image.new('RGB',(800,540),'#F4F7FB'); d=ImageDraw.Draw(img); d.text((25,20),f"{p['region']} | {p['id']} | schematic, NOT road geometry",fill='#142B43')
    compact=[]
    for i,r in enumerate(routes):
        if not r: continue
        d.line([pts[j] for j in [0]+r+[0]],fill=COLORS[i%len(COLORS)],width=3)
        mx=sum(xy[j][0] for j in r)/len(r); my=sum(xy[j][1] for j in r)/len(r); compact.append(sum(math.hypot(xy[j][0]-mx,xy[j][1]-my) for j in r)/len(r))
    for j,(x,y) in enumerate(pts):
        d.ellipse((x-4,y-4,x+4,y+4),fill='#182F46' if j else '#E3A328'); d.text((x+5,y-9),str(j),fill='#182F46')
    img.save(path)
    return {'mean_route_radius_km':sum(compact)/len(compact) if compact else None,'route_count':len(routes),'representation':'local equirectangular projection; not a learned geospatial foundation model'}
