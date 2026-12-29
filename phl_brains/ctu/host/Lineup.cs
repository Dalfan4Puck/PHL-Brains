// Local simultaneous play, driven only by controls after the initial snapshot.
using System.Collections.Generic;
using Unity.Netcode;
using System;
using System.IO;
using System.Linq;
using System.Globalization;
using System.Net;
using System.Net.Sockets;
using UnityEngine;
using UnityEngine.SceneManagement;

namespace PhlSandbox
{
    public static partial class Gym
    {
        static readonly string Dir=Environment.GetEnvironmentVariable("PUCK_TEAM_OUTPUT");
        public static void Boot()
        {
            try
            {
                if (!Application.isBatchMode || String.IsNullOrEmpty(Dir) ||
                    Environment.GetEnvironmentVariable("PHL_RINK")!="s5")
                    throw new InvalidOperationException("Only offline CTU tests can start this evaluator");
                Unity.Netcode.NetworkVariableSerializationTypedInitializers.InitializeSerializer_UnmanagedINetworkSerializable<AudioLevel>();
                Unity.Netcode.NetworkVariableSerializationTypedInitializers.InitializeEqualityChecker_UnmanagedIEquatable<AudioLevel>();
                foreach(var go in Resources.FindObjectsOfTypeAll<GameObject>())
                    if(go.scene.IsValid() && !go.transform.parent)go.SetActive(false);
                var host=new GameObject("Transformer team evaluation");
                UnityEngine.Object.DontDestroyOnLoad(host);
                Physics.simulationMode=SimulationMode.Script; PluginHost.Load(); host.AddComponent<Trial>();
            }
            catch(Exception ex)
            {
                Debug.LogException(ex);
                Application.Quit(1);
            }
        }
    }

    public sealed class Trial:MonoBehaviour
    {
        int step;
        void Start()
        {
            Physics.simulationMode=SimulationMode.Script;
            SceneManager.sceneLoaded+=Loaded;
            SceneManager.LoadSceneAsync("level_default",LoadSceneMode.Additive);
        }
        void Loaded(Scene scene,LoadSceneMode mode)
        {
            if(scene.name!="level_default")return;
            SceneManager.sceneLoaded-=Loaded;
            SceneManager.SetActiveScene(scene);
            step=1;
        }
        void Update()
        {
            if(step==0 || ++step<3)return;
            step=0;
            try
            {
                CultureInfo.CurrentCulture=CultureInfo.InvariantCulture;
                Rink.PrepareBoards();
                var r=new Lineup(); r.Open(); Rink.Check(r.Actors);
                using var pipe=new TcpClient(AddressFamily.InterNetwork);
                pipe.NoDelay=true;
                pipe.ReceiveTimeout=120000;
                pipe.SendTimeout=120000;
                pipe.Connect(IPAddress.Loopback,Int32.Parse(Environment.GetEnvironmentVariable("PUCK_TEAM_PORT")));
                using var stream=pipe.GetStream();
                using var input=new BinaryReader(stream);
                using var output=new BinaryWriter(stream);
                output.Write(System.Text.Encoding.ASCII.GetBytes(Environment.GetEnvironmentVariable("PUCK_TEAM_ID")));
                output.Write(r.Actors[0].dt);
                output.Flush();
                int left=0;
                while(true)
                {
                    int op=input.ReadInt32();
                    if(op==0){Rink.Summary(r.Actors);break;} if(op==3 && --left>=0){r.Mid(input,output);continue;}
                    if(op==1)
                    {
                        r.Begin(input);
                        left=9000;
                    }
                    else if(op==2 && --left>=0)r.Advance(input);
                    else throw new InvalidDataException("Invalid team request");
                    r.Report(output);
                }
            }
            catch(Exception ex)
            {
                Debug.LogException(ex);
            }
            finally
            {
                // The evaluation process ends here, before returning to a menu.
                PluginHost.Release(); Application.Quit();
            }
        }
    }

    public sealed class ContactFace:MonoBehaviour
    {
        internal Rink rink;
        internal bool wall,net;
        internal int back,fore,gate,blade,pad,bodyHit,enter,exit;
        internal float impulse;
        void OnTriggerEnter(Collider c)
        {
            if(rink!=null && c.TryGetComponent<GoalTrigger>(out _))gate=Math.Sign(c.bounds.center.z);
        }
        internal float alignment;
        void OnCollisionEnter(Collision c)=>Read(c,true);
        void OnCollisionStay(Collision c)=>Read(c);
        void OnCollisionExit(Collision c)
        {
            if(rink!=null && c.rigidbody==rink.stick.Rigidbody && c.collider.CompareTag("Stick Blade"))exit=1;
        }
        void Read(Collision c,bool first=false)
        {
            if(rink==null)
            {
                string name=c.collider.name.ToLowerInvariant();
                if(name.Contains("board") || c.gameObject.layer==12)wall=true;
                // The cage blocks skaters using a separate solid called
                // "Player" on layer 16, distinct from the net mesh.
                var box=c.collider.bounds;
                bool cage=c.collider.gameObject.layer==16 && Mathf.Abs(box.center.x)<.15f
                    && Mathf.Abs(Mathf.Abs(box.center.z)-40.72f)<.5f;
                if(cage || name.Contains("goal") || name.Contains("net") || name.Contains("post"))net=true;
                return;
            }
            if (c.rigidbody==rink.body.Rigidbody && c.impulse.sqrMagnitude>1e-6f)
            {
                bodyHit=1;
                if(c.collider.GetComponentInParent<PlayerLegPad>())pad=1;
                return;
            }
            if(c.rigidbody!=rink.stick.Rigidbody || !c.collider.CompareTag("Stick Blade") ||
               c.contactCount==0 || c.impulse.sqrMagnitude<=1e-6f)return;
            if(first)enter=1;
            blade=1;
            impulse+=c.impulse.magnitude;
            var tr=rink.stick.transform;
            float a=rink.input.BladeAngleInput.ServerValue*(12.5f*Mathf.Deg2Rad);
            var axis=(tr.rotation*new Vector3(Mathf.Cos(a),Mathf.Sin(a),0))*rink.hand;
            var p=rink.puck.Rigidbody.worldCenterOfMass;
            for(int j=0;j<c.contactCount;j++)
            {
                ContactPoint hit=c.GetContact(j);
                Vector3 n=hit.normal,offset=p-hit.point;
                if(Vector3.Dot(n,offset)<0)n=-n;
                float side=Vector3.Dot(n,axis);
                if(Mathf.Abs(side)>Mathf.Abs(alignment))alignment=side;
                // Require an aligned native contact plane. An edge, shaft
                // or tip contact without a clear face stays unclassified.
                if(Mathf.Abs(side)<.55f || side*Vector3.Dot(offset,axis)<.015f)continue;
                if(side>0)back=1;
                else fore=1;
            }
        }
    }

    sealed partial class Lineup
    {
        internal readonly Rink[] Actors=new Rink[10];

        readonly float[] report=new float[19+10*60];
        readonly byte[] packet=new byte[(19+10*60)*4];
        readonly float[] initial=new float[19];
        internal Lineup()
        {
            for(int j=0;j<10;j++)
            {
                bool keeper=j==4 || j==9;
                Actors[j]=new Rink(Actors[0], keeper ? (j==4 ? 1:0):-1);
                Actors[j].Init(j);
            }


            Debug.Log("Team arena ready. Puck mass "+Actors[0].puck.Rigidbody.mass);
        }

        void Step(float fraction,bool first)
        {
            foreach(var r in Actors)if(r.Active)r.PrePhysics(fraction,first);
            Physics.Simulate(Actors[0].dt);
            foreach(var r in Actors)if(r.Active)r.PostPhysics();
        }

        internal void Begin(BinaryReader stream)
        {
            for(int i=0;i<19;i++)initial[i]=Rink.Read(stream);
            int focus=stream.ReadInt32();
            foreach(var r in Actors)r.Load(stream);
            if(focus<0 || focus>=Actors.Length || !Actors[0].Active || !Actors[focus].Active)
                throw new InvalidDataException("Expected a primary skater and an active focus");
            var rb=Actors[0].puck.Rigidbody;
            Rink.Restore(rb,new Vector3(13,.06f,0),Quaternion.identity,Vector3.zero,Vector3.zero);
            Physics.SyncTransforms();
            foreach(var r in Actors)if(r.Active)r.Neutral();
            Physics.SyncTransforms();
            // Settle all active skaters at least six metres apart. Never
            // let one player's reset tick advance a teammate's initial pose.
            for(int i=0;i<55;i++)Step(1,false);
            if(Actors[0].puck.IsTouchingStick)throw new InvalidDataException("Contact in neutral");
            Rink.Restore(rb,Rink.V(initial,4),Rink.Q(initial,12),Rink.V(initial,7),Rink.V(initial,16));
            foreach(var r in Actors)if(r.Active)r.Spawn();
            Physics.SyncTransforms();

        }

        internal void Advance(BinaryReader stream)
        {
            int n=stream.ReadInt32();
            if(n<1 || n>10)throw new InvalidDataException("Wrong tick count");
            foreach(var r in Actors)r.Instruct(stream);
            for(int j=1;j<=n;j++)Step(j/(float)n,j==1);
        }
        internal void Report(BinaryWriter output)
        {
            Array.Clear(report,0,report.Length);
            Actors[0].PuckState(report);
            for(int i=0;i<10;i++) if(Actors[i].Active)Actors[i].Report(report,19+i*60);
            Buffer.BlockCopy(report,0,packet,0,packet.Length);
            output.Write(packet);

            output.Flush();
        }
    }

    sealed partial class Rink
    {
        internal bool Active { get; private set; }
        int index,side;
        internal int hand;
        float stamina;
        Action softContact;
        bool ReadingForce=>false;
        void SnapshotStride(){}
        ContactFace face,collision;
        int bladeTicks,backTicks,foreTicks,wallTicks,netTicks,bodyTicks,padTicks,entries,exits;
        float impact;
        readonly float[] seed=new float[50];
        readonly float[] command=new float[12];
        Vector2 position,target;
        int roll,dash;
        bool sprinting;
        internal void Init(int i)
        {
            if(!ctu)throw new InvalidOperationException("CTU must be configured");
            index=i;
            side=i<5?1:-1;
            var team=side==1?PlayerTeam.Red:PlayerTeam.Blue;
            var role=goalie?PlayerRole.Goalie:PlayerRole.Attacker;
            Get<NetworkVariable<PlayerGameState>>(player,"gameState").Reset(new PlayerGameState{
                Team=team,Role=role});
            face=puck.gameObject.AddComponent<ContactFace>();
            face.rink=this;
            collision=body.gameObject.AddComponent<ContactFace>();
            var soft=body.GetComponent<SoftCollider>();
            if(soft && soft.isActiveAndEnabled)softContact=Tick(soft);
            var mesh=body.PlayerMesh;
            var kit=Get<List<Jersey>>(mesh.PlayerGroin,"jerseys").First(j=>j.IsForTeam(team));
            var hat=Get<List<Headgear>>(mesh.PlayerHead,"headgear").First(h=>h.IsForRole(role));
            mesh.SetHeadgearID(hat.ID,role);
            mesh.SetJerseyID(kit.ID,team);
            mesh.SetNumber(new[]{"11","19","26","28","30"}[index%5]);
            mesh.SetUsername("");
            OnIdentity(); if(i==0||i==4||i==5||i==9)
                Debug.Log($"Slot {index} jersey {team} {kit.ID} helmet {hat.ID} soft contact {softContact!=null}");
        }
        internal static float Read(BinaryReader input)
        {
            float v=input.ReadSingle();
            if(float.IsNaN(v)||Mathf.Abs(v)>1e4f)throw new InvalidDataException("Invalid value");
            return v;
        }
        internal static Vector3 V(float[] a,int i)=>new Vector3(a[i],a[i+1],a[i+2]);
        internal static Quaternion Q(float[] a,int i)=>new Quaternion(a[i],a[i+1],a[i+2],a[i+3]).normalized;
        internal static void Restore(Rigidbody rb,Vector3 p,Quaternion q,Vector3 v,Vector3 w)
        {
            Place(rb,p,q);
            rb.linearVelocity=v;
            rb.angularVelocity=w;
        }
        void PIDs()
        {
            ResetCtu();
            Get<Vector3PIDController>(pos,"pidController").Reset();
            Get<Vector3PIDController>(stick,"shaftHandlePIDController").Reset();
            Get<Vector3PIDController>(stick,"bladeHandlePIDController").Reset();
            Get<Vector3PIDController>(body.KeepUpright,"pidController").Reset();
            Get<PIDController>(body.Hover,"pidController").Reset();
        }

        internal void Load(BinaryReader stream)
        {
            var d=seed;
            for(int i=0;i<d.Length;i++)d[i]=Read(stream);
            Active=d[0]!=0;
            body.gameObject.SetActive(Active);
            stick.gameObject.SetActive(Active);
            player.gameObject.SetActive(Active);
            if(!Active)return;
            if(d[0]!=side||Mathf.Abs(d[1])!=1||d[2]!=(goalie?1:0))
                throw new InvalidDataException("Role or handedness mismatch");
            hand=(int)d[1];
            Hand(hand<0);
            var angle=VectorMath.Vector2Clamp(new Vector2(d[48],d[49]),
                input.MinimumStickRaycastOriginAngle,input.MaximumStickRaycastOriginAngle);
            input.StopInput.ServerValue=input.SlideInput.ServerValue=input.SprintInput.ServerValue=false;
            input.ExtendLeftInput.ServerValue=input.ExtendRightInput.ServerValue=false;
            input.LateralLeftInput.ServerValue=input.LateralRightInput.ServerValue=false;
            input.MoveInput.ServerValue=Vector2.zero;
            body.Movement.Sprint=sprinting=false;
            body.HasDashed=body.HasDashExtended=false;
            dash=0;dashAge=dashDuration;body.Laterality=0;
            roll=(int)Mathf.Clamp(d[35],-4,4);
            input.BladeAngleInput.ServerValue=(sbyte)roll;
            var ray=Get<GameObject>(pos,"raycastOrigin").transform;
            ray.localPosition=Get<Vector3>(pos,"raycastOriginInitialLocalPosition");
            ray.localRotation=Quaternion.Euler(angle);
            Get<GameObject>(pos,"bladeTargetFocusPoint").transform.localPosition=
                Get<Vector3>(pos,"bladeTargetFocusPointInitialLocalPosition");
            Get<GameObject>(stick,"rotationContainer").transform.localRotation=Quaternion.identity;
            aim=sent=target=position=input.StickRaycastOriginAngleInput.ServerValue=angle;
            Set(pos,"raycastOriginAngle",angle);
            PIDs();
            Place(body.Rigidbody,new Vector3((index%5-2)*6,Start.y,-side*12f),
                  Quaternion.LookRotation(Vector3.forward*side));
        }
        internal void Neutral()
        {
            pos.TryGetStickPose(aim,out var p,out var q);
            Place(stick.Rigidbody,p,q);
        }

        internal void Spawn()
        {
            var d=seed;
            PIDs();
            Restore(body.Rigidbody,V(d,4),Q(d,7),V(d,11),V(d,14));
            Restore(stick.Rigidbody,V(d,22),Q(d,25),V(d,29),V(d,32));
            stamina=Mathf.Clamp01(d[17]);
            input.MoveInput.ServerValue=new Vector2(d[36],d[37]);
            body.Movement.Sprint=d[19]>.5f;
            input.SlideInput.ServerValue=d[20]>.5f;
            input.StopInput.ServerValue=d[21]>.5f;
            down.Reset(input.SlideInput.ServerValue);
            braking.Reset(input.StopInput.ServerValue);
            if(goalie)
            {
                input.ExtendLeftInput.ServerValue=d[42]>.5f;
                input.ExtendRightInput.ServerValue=d[43]>.5f;
                leftPad.Reset(input.ExtendLeftInput.ServerValue);
                rightPad.Reset(input.ExtendRightInput.ServerValue);
                left.Step(down.Value,leftPad.Value,1f);
                right.Step(down.Value,rightPad.Value,1f);
            }
            Clear();
        }
        void Clear()
        {
            bladeTicks=backTicks=foreTicks=wallTicks=netTicks=bodyTicks=padTicks=entries=exits=0;
            impact=face.alignment=0;
            face.gate=0;
        }
        static int Key(float x)=>Mathf.Clamp(Mathf.RoundToInt(x),-1,1);
        internal void Instruct(BinaryReader stream)
        {
            var u=command;
            for(int i=0;i<u.Length;i++)u[i]=Read(stream);
            if(!Active)return;
            input.MoveInput.ServerValue=new Vector2(Key(u[0]),Key(u[1]));
            sprinting=u[2]>.5f;
            input.SlideInput.ServerValue=u[3]>.5f;
            input.StopInput.ServerValue=u[4]>.5f;
            roll=Mathf.Clamp(Mathf.RoundToInt(u[5]),-4,4);
            position=aim;
            target=new Vector2(u[6],u[7]);
            if(goalie)
            {
                input.ExtendLeftInput.ServerValue=u[8]>.5f;
                input.ExtendRightInput.ServerValue=u[9]>.5f;
                input.LateralLeftInput.ServerValue=u[10]<-.5f;
                input.LateralRightInput.ServerValue=u[10]>.5f;
                dash=Key(u[11]);
            }
            Clear();
        }
        internal void PrePhysics(float fraction,bool first)
        {
            var m=body.Movement;
            if(first && goalie && dash!=0 && !body.HasDashed)Dash(dash);
            m.Sprint=sprinting && !input.SlideInput.ServerValue && body.IsGrounded &&
                     (m.Sprint?stamina>0:stamina>.25f);
            float regen=Regeneration();
            stamina=Mathf.Clamp01(stamina+dt*(m.Sprint?-1f/drain:regen));
            int prev=input.BladeAngleInput.ServerValue;
            input.BladeAngleInput.ServerValue=(sbyte)(prev+Math.Sign(roll-prev));
            var delta=Vector2.Lerp(position,target,fraction)-aim;
            ApplyMouse(Mathf.Round(delta.y*10),Mathf.Round(delta.x*10),.1f);
            collision.wall=collision.net=false;
            face.back=face.fore=face.blade=face.pad=face.bodyHit=face.enter=face.exit=0;
            face.impulse=0;
            BeforePhysics(index==0);
            softContact?.Invoke();
        }
        internal void PostPhysics()
        {
            body.PlayerMesh.LookAt(stick.BladeHandlePosition,dt);
            bladeTicks+=face.blade;
            if(collision.wall)wallTicks++;
            if(collision.net)netTicks++;
            if(face.back!=face.fore){backTicks+=face.back;foreTicks+=face.fore;}
            bodyTicks+=face.bodyHit;
            padTicks+=face.pad;
            entries+=face.enter;exits+=face.exit;
            impact+=face.impulse;
        }
        static void Put(float[] a,int i,Vector3 v) {a[i]=v.x;a[i+1]=v.y;a[i+2]=v.z;}
        static void Put(float[] a,int i,Quaternion q) {a[i]=q.x;a[i+1]=q.y;a[i+2]=q.z;a[i+3]=q.w;}
        static void Transform(float[] a,int i,Rigidbody rb)
        {
            Put(a,i,rb.position);
            Put(a,i+3,rb.rotation);
            Put(a,i+7,rb.linearVelocity);
            Put(a,i+10,rb.angularVelocity);
        }
        internal void PuckState(float[] d)
        {
            var rb=puck.Rigidbody;
            Put(d,4,rb.position);
            Put(d,7,rb.linearVelocity);
            d[11]=face.gate;
            Put(d,12,rb.rotation);
            Put(d,16,rb.angularVelocity);
        }
        internal void Report(float[] d,int j)
        {
            d[j]=side;d[j+1]=hand;d[j+2]=goalie?1:0;
            d[j+3]=body.HasFallen?1:0;
            Transform(d,j+4,body.Rigidbody);
            d[j+17]=stamina;d[j+18]=body.Movement.Speed;
            d[j+19]=body.Movement.Sprint?1:0;
            d[j+20]=body.IsSliding?1:0;
            d[j+21]=body.IsStopping?1:0;
            Transform(d,j+22,stick.Rigidbody);
            d[j+35]=input.BladeAngleInput.ServerValue;
            d[j+36]=input.MoveInput.ServerValue.x;
            d[j+37]=input.MoveInput.ServerValue.y;
            if(goalie)
            {
                d[j+42]=leftPad.Value?1:0;
                d[j+43]=rightPad.Value?1:0;
                d[j+44]=(int)body.PlayerMesh.PlayerLegPadLeft.State;
                d[j+45]=(int)body.PlayerMesh.PlayerLegPadRight.State;
            }
            d[j+46]=entries;d[j+47]=exits;
            d[j+48]=aim.x;d[j+49]=aim.y;
            d[j+50]=bladeTicks;d[j+51]=impact;
            d[j+52]=wallTicks;d[j+53]=netTicks;
            d[j+54]=backTicks;d[j+55]=foreTicks;
            d[j+56]=bodyTicks;d[j+57]=padTicks;
            d[j+58]=face.alignment;
            d[j+59]=body.Laterality;
        }
    }
}
