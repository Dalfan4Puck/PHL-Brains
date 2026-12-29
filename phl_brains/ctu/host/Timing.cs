// Additional measurements at each physics update, plus wrist inputs before
// that update. No extra simulation, clock scaling, or puck state changes.
using System;
using System.IO;
using UnityEngine;

namespace PhlSandbox
{
    sealed partial class Rink
    {
        internal void Wrist(BinaryReader reader)
        {
            float wheel=Read(reader);
            var angle=new Vector2(Read(reader),Read(reader));
            if(!Active || !Mathf.Approximately(wheel,Mathf.Round(wheel)) ||
               Mathf.Abs(wheel)>4 || angle.x< -25.01f || angle.x>80.01f || Mathf.Abs(angle.y)>92.51f)
                throw new InvalidDataException("Invalid stick input");
            // Set the two endpoints of this tick's requested ray. The existing
            // ApplyMouse, clamp, rotation, input rounding and two PIDs still run.
            position=target=angle;
            roll=(int)wheel;
        }
    }

    sealed partial class Lineup
    {
        readonly MemoryStream micro=new MemoryStream(26300);
        Impact sensors;
        internal void Open()
        {
            sensors=Actors[0].puck.gameObject.AddComponent<Impact>();
        }

        internal void Mid(BinaryReader stream,BinaryWriter output)
        {
            int n=stream.ReadInt32();
            int bits=stream.ReadInt32();
            if(n<1 || n>10 || bits<0 || bits>1023)
                throw new InvalidDataException("Invalid optical clock");
            foreach(var r in Actors)r.Instruct(stream);
            micro.SetLength(0);micro.Position=0;
            using(var slice=new BinaryWriter(micro,System.Text.Encoding.ASCII,true))
            {
                for(int j=1;j<=n;j++)
                {
                    for(int i=0;i<10;i++)if((bits&(1<<i))!=0)Actors[i].Wrist(stream);
                    sensors.Clear();
                    Step(j/(float)n,j==1);
                    Array.Clear(report,0,report.Length);
                    Actors[0].PuckState(report);
                    for(int i=0;i<10;i++)if(Actors[i].Active)Actors[i].Report(report,19+i*60);
                    Buffer.BlockCopy(report,0,packet,0,packet.Length);
                    slice.Write(packet);
                    slice.Write(sensors.bar);
                    slice.Write(sensors.post);
                    slice.Write(sensors.blade);
                    slice.Write(Actors[0].puck.IsTouchingStick?1f:0f);
                }
            }
            output.Write(micro.GetBuffer(),0,(int)micro.Length);
            // The public viewer still gets a single frame per 30 Hz observation.

            output.Flush();
        }
    }
}
