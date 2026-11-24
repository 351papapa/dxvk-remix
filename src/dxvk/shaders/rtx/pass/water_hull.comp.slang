#include "rtx/pass/water_hull_args.h"
layout(push_constant) ConstantBuffer<WaterHullArgs> args;
layout(binding=222) StructuredBuffer<float2> source;
layout(binding=223) RWStructuredBuffer<float2> target;
layout(binding=224) StructuredBuffer<float> waterMap;
layout(binding=225) StructuredBuffer<WaterHullForce> forces;
layout(binding=226) RWStructuredBuffer<float> pressure;
layout(binding=WATER_HULL_CAPS) RWStructuredBuffer<float> hullCaps;
float level(int2 c) {
  float2 world=float2(args.originX,args.originY)+float2(c)*args.spacing;
  int2 m=int2(floor((world-float2(args.waterMapOriginX,args.waterMapOriginY))/args.waterMapCellSize));
  if(any(m<0)||any(m>=128)) { return -1e20f; }
  return waterMap[m.y*128+m.x];
}
bool wet(int2 c) { return all(c>0)&&all(c<HULL_SIDE-1)&&level(c)>-10000; }
float totalHeight(int2 c,int2 n,float own) {
  if(!wet(n)||abs(level(c)-level(n))>.1f) { return own; }
  uint i=n.y*HULL_SIDE+n.x;
  return source[i].x+pressure[i];
}
// Compact, smooth pressure support. Resolve each lobe across the hull grid's cells.
float shoulderPulse(float offset, float width) {
  const float t = saturate(1.0f - abs(offset) / width);
  return t * t * (3.0f - 2.0f * t);
}

float boatShoulderPressure(float along, float side, float halfBeam, float spacing) {
  if (along <= -3.2f || along >= 1.15f) { return 0.0f; }

  const float aft = saturate(-0.5f * along);
  const float width = max(1.8f * spacing, 0.78f * halfBeam);
  // Start outside the cap's 0.8 m fringe, then open the shoulders behind the hull.
  const float crestAt = halfBeam * (1.0f + 1.05f * aft) + 1.0f;
  const float troughAt = crestAt - 1.25f * width;
  if (side >= crestAt + width || side <= troughAt - width) { return 0.0f; }

  const float fade = smoothstep(-3.2f, -1.45f, along) * (1.0f - smoothstep(0.4f, 1.15f, along));
  const float crest = shoulderPulse(side - crestAt, width);
  const float trough = shoulderPulse(side - troughAt, width);
  // The solver accelerates from the Laplacian of height + pressure. A pressure
  // minimum lifts the surface; the weaker inboard maximum leaves a shallow trough.
  return fade * ((0.29f - 0.12f * aft) * trough - 0.75f * crest);
}

[shader("compute")]
[numthreads(64,1,1)]
void main(uint3 tid:SV_DispatchThreadID) {
  uint id=tid.x;if(id>=HULL_COUNT) { return; }
  int2 c=int2(id%HULL_SIDE,id/HULL_SIDE);
  if(args.operation==0) { target[id]=0;return; }
  if(args.operation==1) {
    int2 old=c+int2(args.shiftX,args.shiftY);
    float2 v=0;
    if(wet(c)&&all(old>0)&&all(old<HULL_SIDE-1)) { v=source[old.y*HULL_SIDE+old.x]; }
    target[id]=v;return;
  }
  if(args.operation==2) {
    float p=0;
    float cap=0;
    if(wet(c)) {
      float2 world=float2(args.originX,args.originY)+float2(c)*args.spacing;
      const float waterLevel = level(c);
      for(uint i=0;i<args.forceCount;++i) {
        WaterHullForce boat=forces[i];
        int2 sourceCell=int2(round((float2(boat.x,boat.y)-float2(args.originX,args.originY))/args.spacing));
        if(abs(waterLevel-level(sourceCell))>.1f) { continue; }
        float2 motion=float2(boat.vx,boat.vy);
        float speed=length(motion);
        if(speed<.2f) { continue; }
        float2 dir=motion/speed,side=float2(-dir.y,dir.x);
        // Events are emitted at the stern; move the pressure footprint toward the hull.
        float2 delta=world-float2(boat.x,boat.y)-dir*boat.length;
        const float2 local=float2(dot(delta,dir),dot(delta,side));
        const float2 extent = float2(max(boat.length, 1.0f), max(boat.radius, 0.6f));
        const float2 q = local / extent;
        const bool isBoat = boat.boatFootprint == 1.0f;
        const float pressureStrength = min(0.45f * (speed / 12.0f) * (speed / 12.0f) * args.strength, 0.9f);
        if (all(abs(q) <= 3.0f)) {
          if(args.boatHullWaveCap && isBoat) {
            const float2 extents=float2(boat.length,boat.radius);
            const float distanceOutside=length(max(abs(local)-extents,0.0f));
            cap=max(cap,1.0f-smoothstep(0.0f,0.8f,distanceOutside));
          }
          p += pressureStrength * exp(-0.5f * dot(q,q));
        }
        if (isBoat) {
          p += min(pressureStrength, 0.50f) * boatShoulderPressure(q.x, abs(local.y), extent.y, args.spacing);
        }
      }
    }
    pressure[id] = clamp(p, -0.65f, 1.2f);
    if(args.boatHullWaveCap) { hullCaps[id]=cap; }
    return;
  }
  if(!wet(c)) { target[id]=0;return; }
  float2 value=source[id];
  float own=value.x+pressure[id];
  float lap=totalHeight(c,c+int2(1,0),own)+totalHeight(c,c-int2(1,0),own)
    +totalHeight(c,c+int2(0,1),own)+totalHeight(c,c-int2(0,1),own)-4*own;
  float edge=min(min(c.x,c.y),min(128-c.x,128-c.y));
  float loss=1-saturate(edge/10.f);
  value.y=(value.y+args.speed*args.speed*lap/(args.spacing*args.spacing)*args.dt)*exp(-(args.damping+8*loss*loss)*args.dt);
  float next=value.x+value.y*args.dt;
  value.x=clamp(next,-args.maxHeight,args.maxHeight);
  if((next>=args.maxHeight&&value.y>0)||(next<=-args.maxHeight&&value.y<0)) { value.y=0; }
  target[id]=value;
}
