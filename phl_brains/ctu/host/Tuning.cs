// Offline only. Install actual CTU physics hooks, feed the normal tick methods
// from our simulation clock and call the spawn hooks on unspawned objects.
// No Workshop installation, game network, client panel, file settings or server.
using System;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Collections.Generic;
using Unity.Netcode;
using UnityEngine;
using Unity.Collections;
using HarmonyLib;
using CompetitivePuckTweaks.src;
using Ctu=CompetitivePuckTweaks.src.PluginCore;
using U=UnityEngine.Object;

namespace PhlSandbox
{
    static class PluginHost
    {
        internal static void Release()
        {
            var n=NetworkManager.Singleton;
            if(n&&!n.IsListening&&n.IsServer)
                typeof(NetworkClient).GetProperty("IsServer",BindingFlags.Instance|BindingFlags.NonPublic|BindingFlags.Public).SetValue(n.LocalClient,false);
        }
        internal static void Load()
        {
            string plugin=Path.Combine(Path.GetDirectoryName(Application.dataPath),"Plugins","CompTweaksUnlimited.dll");
            if(!Application.isBatchMode || Physics.simulationMode!=SimulationMode.Script ||
                !File.Exists(plugin) || string.IsNullOrEmpty(Environment.GetEnvironmentVariable("PUCK_TEAM_ID")))
                throw new InvalidOperationException("CTU fixture requires an isolated batch cache");
            var assembly=Assembly.LoadFrom(plugin);
            Debug.Log($"CTU binary {assembly.GetName().Name} {assembly.ManifestModule.ModuleVersionId}");
        }
    }

    sealed partial class Rink
    {
        static readonly Assembly Lib=typeof(Ctu).Assembly;
        const BindingFlags anyStatic=BindingFlags.Public|BindingFlags.NonPublic|BindingFlags.Static;
        static Type Kind(string name)=>Lib.GetType("CompetitivePuckTweaks.src."+name,true);
        static object Run(string kind,string method,params object[] args)=>
            (Kind(kind).GetMethod(method,anyStatic)??throw new MissingMethodException(kind,method)).Invoke(null,args);
        static CompetitivePuckTweaks.src.ModConfig Config=>Ctu.config;
        bool ctu;
        static string preset;
        static Action<bool> skating;
        static int pairsSeen,pairsAdjusted,puckTicks;
        static float triggerRatio;
        float stockLimit,slideMultiplier,slideHeight,drain,peak,output;
        FloatComponent speedAverage,turnTimer;
        public float PuckScale=>Config.PuckScale;
        static readonly string[] patches={
            "MovementPatch","ScalingTurnSpeedPatch","MovementTurnSlideCapPatch","MovementTurnAirborneCapPatch",
            "Movement_Move_Patch","CtuLightCarveAssistMovePrefix","CtuLightCarveAssistMovePostfix",
            "CtuLightCarveAssistSkatePrefix","CtuLightCarveAssistSkatePostfix",
            "VelocityLeanPatch","StickPositionerAwakePatch","StickFixedUpdatePatch","BoardBounceAdjustments_Patch",
            "StickPositionerTestingPatch","StickHandleTestingPatch","StickBladeAngleStepPatch",
            "StickBladeKLinCompensationPatch","HeightDragTweak","GoalieIdlePadSpreadUpdatePatch"
        };

        public static void PrepareBoards()
        {
            preset=Environment.GetEnvironmentVariable("PUCK_TUNER");
            if(preset!="s4" && preset!="s5")throw new InvalidDataException("No CTU preset");
            var gov=Kind("ConfigAuthority");
            if(preset=="s5")
                Ctu.config=(CompetitivePuckTweaks.src.ModConfig)Run("CptConfigPresets","LoadEmbeddedServerDefaults");
            else
            {
                using var stream=Lib.GetManifestResourceStream("CompTweaksUnlimited.PhlTuner.json");
                using var reader=new StreamReader(stream);
                string json=reader.ReadToEnd();
                Ctu.config=CompetitivePuckTweaks.src.ModConfig.LoadFromPresetJson(json);
                Run("CtuExclusiveFields","ApplyVanillaForMissingPhlKeys",Config,json);
            }
            if(!NetworkManager.Singleton)new GameObject("Local physics only").AddComponent<NetworkManager>();
            var nm=NetworkManager.Singleton;
            if(nm.IsListening||nm.IsClient)throw new InvalidOperationException("Network must be closed");
            // Select the server-side branch for the local carve and edge calculations.
            // Never create a transport or call StartServer on the offline manager.
            typeof(NetworkClient).GetProperty("IsServer",fields).SetValue(nm.LocalClient,true);
            if(!nm.IsServer||nm.IsListening)throw new InvalidOperationException("No local server physics");
            gov.GetProperty("ConfigReadyFromServer",anyStatic).SetValue(null,true);
            Run("ConfigAuthority","ApplyConfigSideEffects");
            var set=new Harmony("phl.sandbox.ctu");
            foreach(string name in patches)
            {
                var hooks=set.CreateClassProcessor(Kind(name)).Patch();
                if(hooks==null||hooks.Count==0)throw new InvalidOperationException("No hooks: "+name);
            }
            Run("BoardColliderRuntimeSync","ApplyFromConfig");
            var goals=U.FindObjectsByType<GoalTrigger>();
            if(goals.Length!=2)throw new InvalidDataException("Expected two goal triggers, saw "+goals.Length);
            var box=goals[0].GetComponent<Collider>();
            var before=box.bounds;
            Run("GoalNetVisualSync","MarkLevelBaselinesReady");
            Run("GoalNetVisualSync","ApplyAllGoals");
            Physics.SyncTransforms();
            var after=box.bounds;
            triggerRatio=after.size.x/before.size.x;
            Physics.ContactModifyEvent+=InspectPair;
            Physics.ContactModifyEventCCD+=InspectPair;
            string version=Lib.GetType("CompetitivePuckTweaks.Constants").GetField("MOD_VERSION",anyStatic).GetRawConstantValue().ToString();
            Debug.Log($"CTU {version} {preset} hooks {patches.Length}, server physics {nm.IsServer}, listening {nm.IsListening}, dt {Time.fixedDeltaTime} solver {Physics.defaultSolverIterations}, sticks ignored {Physics.GetIgnoreLayerCollision(6,6)}");
            Debug.Log($"CTU cage {before.size:F4} -> {after.size:F4} at {after.center:F4} target width {Config.NetWidthScale}, slide {Config.SlideDrag}, hard drag {Config.GroundOverspeedDrag}, shaft through {Config.ModifyPuckOnShaft}, pads {Config.LegPadMode}");
            if(version!=Environment.GetEnvironmentVariable("PHL_EXPECT_CTU") || Math.Abs(Time.fixedDeltaTime-.01f)>1e-6f || !Physics.GetIgnoreLayerCollision(6,6) ||
               Physics.defaultSolverIterations!=6 || !Config.UsePhysicsModificationEvents || !Config.EnableStickSpeedDecay)
                throw new InvalidOperationException("CTU activation failed");
        }

        // Run after CTU's listeners. Observe the physics-worker copy only.
        static void InspectPair(PhysicsScene scene,NativeArray<ModifiableContactPair> batch)
        {
            for(int i=0;i<batch.Length;i++)
            {
                var p=batch[i];
                bool a=Ctu.StickMeshes.ContainsKey(p.colliderEntityId) && Ctu.PuckIDs.Contains(p.otherColliderEntityId);
                bool b=Ctu.StickMeshes.ContainsKey(p.otherColliderEntityId) && Ctu.PuckIDs.Contains(p.colliderEntityId);
                if(!a && !b)continue;
                var mass=p.massProperties;
                float gain=a?mass.inverseMassScale:mass.otherInverseMassScale;
                System.Threading.Interlocked.Increment(ref pairsSeen);
                if(Math.Abs(gain-Config.StickOnPuckInverseMass)<1e-5)
                    System.Threading.Interlocked.Increment(ref pairsAdjusted);
            }
        }

        static readonly Action<PlayerBody> smooth=(Action<PlayerBody>)Kind("PlayerBodySmoothSkatingTickPatch")
            .GetMethod("Prefix",anyStatic).CreateDelegate(typeof(Action<PlayerBody>));
        static readonly FieldInfo slideField=typeof(PlayerBody).GetField("slideHoverDistance",fields);
        float sinceDash,extendUntil,normalDash;
        static int drops,armings;
        void BodyInputs()
        {
            skating(true);
            try
            {
                // No custom client bindings in this fixture. Only the standing and
                // full butterfly controls common to both goalie policies are sent.
                if(goalie)
                {
                    bool requested=input.SlideInput.ServerValue;
                    if(!requested && (input.ExtendLeftInput.ServerValue||input.ExtendRightInput.ServerValue))
                        throw new InvalidOperationException("Hybrid goalie input not supported by this fixture");
                    GoalieHybridStanceInputPatch.Prefix(body,input);
                }
                PrepareEdges();
                applyInputs(input);
                if(goalie)GoalieHybridStanceInputPatch.Postfix(input);
                smooth(body);
                if(down.Value)
                {
                    slideHeight=(float)slideField.GetValue(body);
                    if(!goalie)drops++;
                }
                if(goalie)sinceDash+=dt;
            }
            finally{skating(false);}
        }

        bool MayDash(int direction)
        {
            bool able=Get<bool>(body,"canDash");
            skating(true);
            bool go;
            try{go=PlayerBodyDashPatch.Prefix(body,direction,ref able,down,ref dashSpeed,braking,ref dashCost);}
            finally{skating(false);}
            if(!go)return false;
            bool chain=sinceDash<=Config.ChainDashPadReturnWindow;
            extendUntil=Config.LegPadMode==2 ? Config.LegPadReturnTime*(chain?Config.ChainDashPadReturnMultiplier:1f) :
                Config.LegPadMode==1 ? 0f:dashDuration*.25f;
            sinceDash=0;
            return true;
        }

        void InitGoalie()
        {
            Run("GoalieIdlePadSpread","ApplyForBody",body);
            var pads=body.gameObject.AddComponent<LegPadHelper>();
            if(!(bool)typeof(LegPadHelper).GetMethod("EnsureLegPadRefs",fields).Invoke(pads,new object[]{body}))
                throw new InvalidOperationException("Unresolved pads");
            Tick(pads,"CacheServerPositionMaps")();
            normalDash=Get<float>(body,"dashVelocity");
        }
        static Vector3 PadShift(PlayerLegPad pad,PlayerLegPadState state)
        {
            if(state!=PlayerLegPadState.Butterfly || Config.LegPadMode!=1)return Vector3.zero;
            var helper=pad.GetComponentInParent<LegPadHelper>();
            return helper.legPadLeft==pad?helper.GetCurrentLeftDiff(state):helper.GetCurrentRightDiff(state);
        }
        void Creation(bool primary)
        {
            GameObject shaft=Get<GameObject>(stick,"shaftHandle");
            float gain=Get<float>(stick,"shaftHandleProportionalGain");
            StickPatch.Postfix(stick,ref shaft,ref gain);
            Set(stick,"shaftHandleProportionalGain",gain);
            if(primary)
            {
                float max=Get<float>(puck,"maxSpeed");
                Vector3 tensor=Get<Vector3>(puck,"stickTensor");
                PuckPatch.Postfix(puck,ref max,ref tensor);
                Set(puck,"maxSpeed",max);
                Set(puck,"stickTensor",tensor);
            }
        }

        void ConfigureCtu()
        {
            ctu=true;
            foreach(var rb in new[]{puck.Rigidbody,body.Rigidbody,stick.Rigidbody})rb.solverIterations=Config.SolverIterations;
            stockLimit=Get<float>(pos,"outputMax");
            speedAverage=pos.GetComponent<FloatComponent>();
            turnTimer=body.Movement.GetComponent<FloatComponent>();
            if(!speedAverage || (!goalie && !turnTimer))throw new InvalidOperationException("Missing CTU state components");
            Run("PlayerBodyRuntimeSync","CaptureVanillaBaselines",body);
            Run("PlayerBodyRuntimeSync","ApplyRuntimeFields",body);
            slideHeight=Get<float>(body,"slideHoverDistance");
            slideMultiplier=Get<float>(body,"slideTurnMultiplier");
            drain=Get<float>(body,"sprintStaminaDrainRate");
            if(goalie)InitGoalie();
        }
        void OnIdentity()=>Run("PlayerBodyVisualSync","ApplyFromConfig",body);

        internal static void Check(Rink[] actors)
        {
            var n=NetworkManager.Singleton;
            skating=(Action<bool>)typeof(NetworkClient).GetProperty("IsServer",fields).GetSetMethod(true).CreateDelegate(typeof(Action<bool>),n.LocalClient);
            skating(false);
            Rink r=actors[0];
            var d=r.puck.Rigidbody;
            float gain=Get<float>(r.stick,"shaftHandleProportionalGain");
            float sf=Get<float>(r.pos,"softCollisionForce");
            float max=Get<float>(r.body.Movement,"maxForwardsSprintSpeed");
            Debug.Log($"CTU registry meshes {Ctu.StickMeshes.Count} puck {Ctu.PuckIDs.Count} mass {d.mass} drag {d.linearDamping} size {r.puck.transform.localScale.x} tensor {r.stickTensor:F5} shaft {gain} soft {sf} sprint {max} drain {r.drain} charge {r.stockLimit} slide {r.slideHeight} x {r.slideMultiplier}");
            if(Math.Abs(triggerRatio-Config.NetWidthScale)>.0001f||Ctu.StickMeshes.Count!=40||Ctu.PuckIDs.Count!=2 ||d.mass!=Config.PuckMass||d.linearDamping!=Config.PuckDrag||
               Math.Abs(r.puck.transform.localScale.x-Config.PuckScale)>1e-5||gain!=Config.ShaftHandleProportionalGain||
               sf!=Config.SoftCollisionForce||max!=Config.MaxForwardsSprintSpeed||
               (r.stickTensor-new Vector3(Config.PuckStickTensorX,Config.PuckStickTensorY,Config.PuckStickTensorZ)).sqrMagnitude>1e-12)
                throw new InvalidOperationException("CTU spawn checks failed");
        }

        void ResetCtu()
        {
            speedAverage.value=0;
            dashSpeed=normalDash;
            sinceDash=float.PositiveInfinity;
            extendUntil=0f;
            if(turnTimer)
            {
                turnTimer.value=0;
                turnTimer.postSlideArmed=turnTimer.wasSliding=false;
                turnTimer.lastPostSlideArmTime=float.NegativeInfinity;
            }
            Set(pos,"outputMin",-stockLimit);
            Set(pos,"outputMax",stockLimit);
            puck.Rigidbody.linearDamping=Config.PuckDrag;
        }
        float Regeneration()
        {
            float seconds=0;
            PlayerBodyFixedUpdatePatch.Prefix(body,ref seconds);
            if(seconds<=0)throw new InvalidOperationException("Missing stamina recovery");
            return 1f/seconds;
        }
        void CtuBefore()
        {
            // The stepper does not return to Update during the trial. Advance
            // the last slide event's age by dt on that same simulated clock.
            if(turnTimer && !float.IsNegativeInfinity(turnTimer.lastPostSlideArmTime))
            {
                if(turnTimer.lastPostSlideArmTime==Time.time)armings++;
                turnTimer.lastPostSlideArmTime-=dt;
            }
        }
        // The stock audio and transport callbacks must remain inactive for unspawned
        // objects. Only Movement and Skate need to see a local authoritative role.
        static void CtuStride(Action move,Action skate)
        {
            skating(true);
            try{move();skate();}
            finally{skating(false);}
        }
        void CtuAfter(bool primary)
        {
            peak=Mathf.Max(peak,speedAverage.value);
            if(!primary)return;
            if(++puckTicks==25)
            {
                output=Get<float>(pos,"outputMax");
                if(output<Config.StickPositionerOutputMax || Get<float>(body.Movement,"forwardsAcceleration")<1f)
                    throw new InvalidOperationException("No CTU ticks");
                Debug.Log($"CTU tick 25 output {output} acceleration {Get<float>(body.Movement,"forwardsAcceleration")} turn {Get<float>(body.Movement,"turnMaxSpeed")}");
            }
        }
        internal static void Summary(Rink[] group)
        {
            Debug.Log($"CTU done {preset} {puckTicks} ticks, {pairsAdjusted}/{pairsSeen} mass pairs, blade mean peak {group.Max(r=>r.peak):F5} cage {triggerRatio:F5} skater slides {drops} enhanced turns {armings}");
        }
    }
}
