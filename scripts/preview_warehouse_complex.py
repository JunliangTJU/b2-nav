#!/usr/bin/env python3
"""Render a real scene tour and validate static scene geometry; no language navigation.

Camera-only headless: replicator stepping must not be reused with RTX lidar.
"""
import argparse,json,math,sys,subprocess
from pathlib import Path
import numpy as np
import yaml
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--tag',default='warehouse_complex_20261124')
    parser.add_argument('--seconds-per-shot',type=float,default=3)
    args=parser.parse_args()
    if args.seconds_per_shot<=0:parser.error('seconds must be positive')
    out=ROOT/'outputs/runs/scenes'/args.tag;out.mkdir(parents=True,exist_ok=True)
    cfg=yaml.safe_load((ROOT/'configs/scenes/warehouse_complex.yaml').read_text())
    mf=yaml.safe_load((ROOT/'configs/runtime_manifest.yaml').read_text())
    from isaacsim.simulation_app import SimulationApp
    app=SimulationApp({'headless':True,'width':1280,'height':720})
    result={'ok':False,'scope':'static_scene_geometry_and_camera_tour_not_navigation','scene':'warehouse_complex'}
    writer=None
    try:
        import cv2, omni.usd,omni.timeline,omni.replicator.core as rep
        from isaacsim.core.api import World
        from isaacsim.core.utils.stage import add_reference_to_stage
        from sim.robot_factory import RobotFactory
        from sim.warehouse_layout import create_warehouse_layout
        from sim.demo_camera import make_camera,move_camera
        from pxr import UsdGeom,Usd
        sc=cfg['scene'];world=World(stage_units_in_meters=1)
        add_reference_to_stage(mf['simulation']['asset_root']+mf['assets']['scenes']['warehouse_complex']['path'],'/World/Environment')
        stage=omni.usd.get_context().get_stage()
        records=create_warehouse_layout(stage,cfg,mf['simulation']['asset_root'])
        result['props']=records
        print('LAYOUT',json.dumps(records,ensure_ascii=False),flush=True)
        bot=RobotFactory.load(world,spawn_translate=sc['spawn']);world.reset()
        pos,_=bot.art.get_world_pose();yaw=math.radians(sc['initial_yaw_deg'])
        bot.art.set_world_pose(position=pos,orientation=np.array([math.cos(yaw/2),0,0,math.sin(yaw/2)]))
        omni.timeline.get_timeline_interface().play()
        cam=make_camera('/World/SceneTour',sc['overview_eye'],sc['overview_target'],res=(1280,720),hz=30,hfov_deg=72)
        for _ in range(80):app.update()
        bot.stop()
        # Conservative occupancy map for the new static props, preserving the warehouse map.
        base=yaml.safe_load((ROOT/'outputs/maps/wh_map.yaml').read_text())
        grid=cv2.imread(str(ROOT/'outputs/maps'/base['image']),cv2.IMREAD_GRAYSCALE)
        if grid is None:raise RuntimeError('base map not found')
        res=base['resolution'];ox,oy,_=base['origin'];H,W=grid.shape
        for r in records:
            lo,hi=r['aabb_min'],r['aabb_max']
            xa=max(0,int(math.floor((lo[0]-ox)/res)));xb=min(W,int(math.ceil((hi[0]-ox)/res))+1)
            ya=max(0,H-int(math.ceil((hi[1]-oy)/res))-1);yb=min(H,H-int(math.floor((lo[1]-oy)/res)))
            grid[ya:yb,xa:xb]=0
        mapdir=ROOT/'outputs/maps';cv2.imwrite(str(mapdir/'warehouse_complex.pgm'),grid)
        updated=dict(base,image='warehouse_complex.pgm')
        (mapdir/'warehouse_complex.yaml').write_text(yaml.safe_dump(updated,sort_keys=False))
        # Reachability with unknown occupied and 0.25m robot-center inflation.
        free=grid>250
        radius=int(math.ceil(.25/res));kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*radius+1,2*radius+1))
        safe=cv2.erode(free.astype(np.uint8),kernel)
        _,labels=cv2.connectedComponents(safe,connectivity=8)
        route=np.asarray(cfg['preview_route']);pts=[]
        for a,b in zip(route[:-1],route[1:]):
            pts.extend(a+(b-a)*t for t in np.linspace(0,1,max(2,int(np.linalg.norm(b-a)/.03))))
        pixels=[(H-1-int((y-oy)/res),int((x-ox)/res)) for x,y in pts]
        route_ok=all(0<=r<H and 0<=c<W and safe[r,c] for r,c in pixels)
        spawn=(H-1-int((sc['spawn'][1]-oy)/res),int((sc['spawn'][0]-ox)/res))
        goal=pixels[-1]
        result['layout_checks']={'prop_count':len(records),'all_collision_shapes_present':all(r['collision_shapes']>0 for r in records),
            'all_bounds_finite':all(np.isfinite(r['aabb_min']+r['aabb_max']).all() for r in records),
            'all_ground_or_stack_heights_correct':all(abs(r['aabb_min'][2]-item['position'][2])<.015 for r,item in zip(records,cfg['warehouse_props'])),
            'reserved_route_free_after_025m_inflation':bool(route_ok),'spawn_to_route_end_connected':bool(labels[spawn]!=0 and labels[spawn]==labels[goal])}
        # Actual physics scene query: downward grid rays must hit each prop's shapes.
        import omni.physx
        query=omni.physx.get_physx_scene_query_interface()
        rays=[]
        for r in records:
            lo,hi=np.array(r['aabb_min']),np.array(r['aabb_max']);hits=0
            for x in np.linspace(lo[0]+.05,hi[0]-.05,5):
                for y in np.linspace(lo[1]+.05,hi[1]-.05,5):
                    hit=query.raycast_closest((float(x),float(y),float(hi[2]+.2)),(0.,0.,-1.),float(hi[2]-lo[2]+.4))
                    if hit.get('hit') and str(hit.get('collision','')).startswith(r['prim_path']):hits+=1
            rays.append({'id':r['id'],'actual_physics_ray_hits':hits})
        result['physics_rays']=rays
        # Stacked items can be occluded by the item above; require exposed categories to respond.
        result['layout_checks']['exposed_props_physx_hit']=all(r['actual_physics_ray_hits']>0 for r in rays if r['id'] in ['forklift_loading','pallet_destination','cart_dispatch','bin_blue_02','carton_island_03'])
        overview=cv2.cvtColor(grid,cv2.COLOR_GRAY2BGR)
        route_px=np.array([[c,r] for r,c in pixels],np.int32)
        cv2.polylines(overview,[route_px],False,(40,160,240),2)
        cv2.imwrite(str(out/'layout_map.png'),overview)
        shots=[
          ('01_overview','COMPLEX WAREHOUSE | SCENE PREVIEW',sc['overview_eye'],sc['overview_target'],[6.2,-2.2,4.6],[4,6,.4]),
          ('02_loading','LOADING ZONE | FORKLIFT + PALLETS',[4.6,4.9,2.6],[6.15,8.0,.8],[4.0,6.3,2.2],[6.25,8.2,.7]),
          ('03_aisle','AISLE | STACKED CARGO + DETOUR',[5.0,.2,2.2],[3.5,5.6,.55],[5.4,1.6,2.0],[3.6,5.5,.55]),
          ('04_robot_view','LOW CAMERA | FUTURE LANGUAGE TARGETS',[4.0,.115,.22],[4.0,5.0,.3],[4.0,.115,.22],[3.5,4.0,.4]),
          ('05_dispatch','DISPATCH | CART + PALLET STACK',[4.4,5.2,2.0],[2.0,8.8,.4],[4.5,7.0,2.0],[2.,9.3,.4])]
        fps=20;video=ROOT/'outputs/videos'/f'{args.tag}.mp4';video.parent.mkdir(parents=True,exist_ok=True)
        temp=out/'tour_raw.mp4';writer=cv2.VideoWriter(str(temp),cv2.VideoWriter_fourcc(*'mp4v'),fps,(1280,720))
        if not writer.isOpened():raise RuntimeError('video writer failed')
        captures=[]
        for name,title,eye,target,end_eye,end_target in shots:
            move_camera(cam,eye,target)
            for _ in range(12):rep.orchestrator.step(rt_subframes=4)
            n=max(2,int(args.seconds_per_shot*fps))
            for i in range(n):
                t=i/(n-1);t=t*t*(3-2*t)
                move_camera(cam,np.array(eye)*(1-t)+np.array(end_eye)*t,np.array(target)*(1-t)+np.array(end_target)*t)
                rep.orchestrator.step(rt_subframes=2)
                rgba=cam.get_rgba()
                if rgba is None or not rgba.size:raise RuntimeError('camera produced no real frame')
                frame=cv2.cvtColor(rgba[:,:,:3].astype(np.uint8),cv2.COLOR_RGB2BGR)
                cv2.rectangle(frame,(0,0),(1280,57),(22,30,39),-1)
                cv2.putText(frame,title,(25,37),cv2.FONT_HERSHEY_SIMPLEX,.78,(240,240,240),2,cv2.LINE_AA)
                cv2.putText(frame,'STATIC SCENE TOUR / NOT AN AUTONOMOUS NAVIGATION RUN',(23,698),cv2.FONT_HERSHEY_SIMPLEX,.57,(230,230,230),1,cv2.LINE_AA)
                writer.write(frame)
                if i==n//2:
                    cv2.imwrite(str(out/(name+'.png')),frame);captures.append(name+'.png')
            print('CAPTURED',name,flush=True)
        writer.release();writer=None
        subprocess.run(['ffmpeg','-v','error','-y','-i',str(temp),'-c:v','libx264','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(video)],check=True)
        temp.unlink()
        result.update(video=str(video.relative_to(ROOT)),screenshots=captures,ok=all(result['layout_checks'].values()))
        print('CHECKS',json.dumps(result['layout_checks']),flush=True)
    except Exception as exc:
        result['error']=repr(exc)
        raise
    finally:
        if writer is not None:writer.release()
        (out/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
        print('SCENE_RESULT',str(out/'result.json'),'ok=',result['ok'],flush=True)
        app.close()
    return 0 if result['ok'] else 1
if __name__=='__main__':sys.exit(main())
