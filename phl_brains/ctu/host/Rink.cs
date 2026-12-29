using System;
using System.IO;
using System.Linq;
using System.Reflection;
using UnityEngine;
using Unity.Netcode;
using Object = UnityEngine.Object;

namespace PhlSandbox
{
    // Independent of the policy. Check which collider caused the game's stick flag.
    public sealed class BladeSensor : MonoBehaviour
    {
        public bool blade;
        public float impulse;
        void OnCollisionEnter(Collision collision) => Record(collision);
        void OnCollisionStay(Collision collision) => Record(collision);
        void Record(Collision c)
        {
            if (c.gameObject.TryGetComponent<Stick>(out _) && c.collider.CompareTag("Stick Blade"))
            {
                blade=true;
                impulse+=c.impulse.magnitude;
            }
        }
    }

    // One skater, their stick and a shared puck on the installed rink.
    // Run the installed components with a manual physics clock, without starting a network.
    sealed partial class Rink
    {
        public readonly Player player;
        public readonly PlayerBody body;
        public readonly Stick stick;
        public readonly StickPositioner pos;
        public readonly Puck puck;
        public readonly PlayerInput input;
        public readonly BladeSensor sensor;
        public readonly float dt;
        public Vector2 aim;
        Vector2 sent;
        readonly Action strideUpdate,handsUpdate;
        readonly Action<PlayerInput> applyInputs;
        readonly Vector3 normalTensor, stickTensor;
        readonly float weight, height;
        readonly PuckCollisionDetectionModeSwitcher ccd;
        readonly bool nativeArena;
        const BindingFlags fields = BindingFlags.Instance | BindingFlags.NonPublic | BindingFlags.Public;
        static T Get<T>(object o, string field) => (T)o.GetType().GetField(field, fields).GetValue(o);
        static void Set(object o, string field, object value) => o.GetType().GetField(field, fields).SetValue(o, value);
        static Action Tick(object o, string method = "FixedUpdate") =>
            (Action)o.GetType().GetMethod(method, fields).CreateDelegate(typeof(Action), o);
        static T Prefab<T>(string name) where T : Component =>
            Resources.FindObjectsOfTypeAll<T>().Single(x => x.name == name && !x.gameObject.scene.IsValid());

        public readonly Vector3 Start;
        public Rink(Rink partner,int goalieSide)
        {
            nativeArena=true;
            Physics.simulationMode = SimulationMode.Script;
            dt = 1f / Resources.FindObjectsOfTypeAll<PhysicsManager>().First().TickRate;
            if (Mathf.Abs(dt - .01f) > 1e-6f) throw new InvalidOperationException("Expected a 100 Hz exercise");
            Time.fixedDeltaTime = dt;
            if (!NetworkManager.Singleton) new GameObject("Offline").AddComponent<NetworkManager>();
            {
                Physics.SyncTransforms();
                if (!Physics.Raycast(new Vector3(5,4,-29),Vector3.down,out var ice,10f,LayerMask.GetMask("Ice"),QueryTriggerInteraction.Ignore))
                    throw new InvalidOperationException("Stock ice collider missing");
                Start=ice.point;
            }
            player = Object.Instantiate(Prefab<Player>("Player"));
            Get<NetworkVariable<bool>>(player,"isBot").Reset(true);
            goalie=goalieSide>=0;
            Get<NetworkVariable<PlayerGameState>>(player,"gameState").Reset(new PlayerGameState {
                    Team=goalieSide==0?PlayerTeam.Blue:PlayerTeam.Red,Role=goalie?PlayerRole.Goalie:PlayerRole.Attacker});
            input = player.GetComponent<PlayerInput>();
            body = Object.Instantiate(Get<PlayerBody>(player, goalie?"playerBodyGoaliePrefab":"playerBodyAttackerPrefab"));
            pos = Object.Instantiate(Get<StickPositioner>(player, "stickPositionerPrefab"), body.transform, false);
            stick = Object.Instantiate(Get<Stick>(player, goalie?"stickGoaliePrefab":"stickAttackerPrefab"));
            puck = partner!=null ? partner.puck : Object.Instantiate(Prefab<Puck>("Puck"));
            sensor = partner!=null ? partner.sensor : puck.gameObject.AddComponent<BladeSensor>();
            body.Player = pos.Player = stick.Player = player;
            player.StickPositioner = pos;
            player.Stick = stick;
            player.PlayerBody = body;
            {
                // The game applies these on attacker spawn. The default mesh
                // includes goalie pads until the role has been selected.
                body.PlayerMesh.SetLegPadsActive(goalie);
                body.PlayerMesh.SetUsername("PHL");
                body.PlayerMesh.SetNumber("17");
            }
            pos.Handedness = PlayerHandedness.Right;
            typeof(NetworkBehaviour).GetProperty("IsServer", fields).SetValue(stick, true);
            typeof(StickPositioner).GetMethod("PrepareShaftTarget", fields).Invoke(pos, new object[] { stick });
            normalTensor = Get<Vector3>(puck, "defaultTensor");
            Creation(partner==null);
            stickTensor = Get<Vector3>(puck, "stickTensor");
            ccd = puck.GetComponent<PuckCollisionDetectionModeSwitcher>();
            height = Get<float>(body, "hoverDistance");
            weight = -Physics.gravity.y * (Get<float>(body, "gravityMultiplier") - 1);
            Tick(body.Movement, "Start")();
            {
                ConfigureCtu();
                BindEdges();
            }
            applyInputs=(Action<PlayerInput>)typeof(PlayerBody).GetMethod("ApplyInputs", fields)
                              .CreateDelegate(typeof(Action<PlayerInput>), body);
            var move=Tick(body.Movement);
            var skate=Tick(body.Skate);
            Action stride=ctu ? () => CtuStride(move,skate) : move+skate;
            strideUpdate = Tick(body.Hover) + stride + Tick(body.KeepUpright) + Tick(body.VelocityLean);
            handsUpdate = Tick(pos) + Tick(stick);
            if(partner==null) handsUpdate+=Tick(puck);
        }

        public void Hand(bool left)
        {
            pos.Handedness=left?PlayerHandedness.Left:PlayerHandedness.Right;
            Get<NetworkVariable<PlayerHandedness>>(player,"handedness").Reset(pos.Handedness);
        }

        static void Place(Rigidbody rb, Vector3 xyz, Quaternion q)
        {
            rb.transform.SetPositionAndRotation(xyz, q);
            rb.position = xyz; rb.rotation = q;
            rb.linearVelocity = rb.angularVelocity = Vector3.zero;
            rb.WakeUp();
        }

        public void Reset(Vector2 start, float x, float z)
        {
            if(ctu) ResetCtu();
            Place(body.Rigidbody, Start, Quaternion.identity);
            Place(puck.Rigidbody, Start+new Vector3(6, .05f, 0), Quaternion.identity);
            Get<Vector3PIDController>(pos, "pidController").Reset();
            Get<Vector3PIDController>(stick, "shaftHandlePIDController").Reset();
            Get<Vector3PIDController>(stick, "bladeHandlePIDController").Reset();
            Get<Vector3PIDController>(body.KeepUpright, "pidController").Reset();
            Get<PIDController>(body.Hover, "pidController").Reset();
            aim = sent = input.StickRaycastOriginAngleInput.ServerValue = start;
            Set(pos, "raycastOriginAngle", start);
            Physics.SyncTransforms();
            pos.TryGetStickPose(start, out var p, out var q);
            Place(stick.Rigidbody, p, q);
            Physics.SyncTransforms();
            for (int i = 0; i < 55; i++) Step();
            if (puck.IsTouchingStick) throw new InvalidOperationException("Contact during setup");
            Place(puck.Rigidbody, Start+new Vector3(x, .05f, z), Quaternion.identity);
            Physics.SyncTransforms();
        }

        public void Respawn(float pitch, float yaw)
        {
            var start=Get<Vector2>(input, "initialStickRaycastOriginAngle");
            if(pos.Handedness==PlayerHandedness.Left) start.y=-start.y;
            Reset(start, 6, 0);
            for (int i = 0; i < 75; i++)
            {
                Mouse(new Vector2(pitch, yaw), 400);
                Step();
            }
            var location = PuckSpawnLocation.OnIce;
            Place(puck.Rigidbody, PuckUtils.GetSpawnPositionAtStick(player, location), Quaternion.identity);
            PuckUtils.MatchPlayerSpawnMotion(puck, player, location);
            Physics.SyncTransforms();
        }

        static float Wire(float x, float lo, float hi) =>
            NetworkUtils.DecompressShortToFloat(NetworkUtils.CompressFloatToShort(x, lo, hi), lo, hi);
        public Vector2 Mouse(Vector2 goal, float rate)
        {
            var d = Vector2.ClampMagnitude(goal - aim, rate * dt);
            var mouse = new Vector2(Mathf.Round(d.y * 10), Mathf.Round(-d.x * 10));
            ApplyMouse(mouse.x, -mouse.y, .1f);
            return mouse;
        }
        public void ApplyMouse(float dx, float dyDown, float degreesPerCount)
        {
            var lo = input.MinimumStickRaycastOriginAngle;
            var hi = input.MaximumStickRaycastOriginAngle;
            aim = VectorMath.Vector2Clamp(aim + degreesPerCount * new Vector2(dyDown, dx), lo, hi);
            if (Vector2.Distance(sent, aim) > .1f)
            {
                input.StickRaycastOriginAngleInput.ServerValue = new Vector2(Wire(aim.x, lo.x, hi.x), Wire(aim.y, lo.y, hi.y));
                sent = aim;
            }
        }
        public void Step(bool forward = false,int turn=0,bool backward=false)
        {
            input.MoveInput.ServerValue = new Vector2(turn,forward?1:(backward?-1:0));
            BeforePhysics(true);
            sensor.blade = false;
            sensor.impulse=0;
            Physics.Simulate(dt);
            if(nativeArena) body.PlayerMesh.LookAt(stick.BladeHandlePosition,dt);
        }
        void BeforePhysics(bool primary)
        {
            var m = body.Movement;
            BodyInputs();
            m.TurnMultiplier = 1;
            body.Rigidbody.AddForce(Vector3.down * weight, ForceMode.Acceleration);
            body.Hover.TargetDistance = height;
            body.Skate.Intensity = body.Hover.IsGrounded ? 1 : 0;
            body.VelocityLean.AngularIntensity = Mathf.Max(.1f, m.NormalizedMaximumSpeed);
            body.VelocityLean.Inverted = m.IsMovingBackwards;
            if(ctu) ApplyEdges();
            // The singleton is offline. Apply the prefab's server-only inertia and CCD decisions.
            if(primary)
            {
                var rb = puck.Rigidbody;
                rb.inertiaTensor = puck.IsTouchingStick ? stickTensor : normalTensor;
                rb.inertiaTensorRotation = Quaternion.identity;
                if (ccd)
                {
                    PhysicsUtils.SetRigidbodyCollisionDetectionMode(rb, ccd.IsContactingStick ? CollisionDetectionMode.ContinuousSpeculative : CollisionDetectionMode.ContinuousDynamic);
                    ccd.IsContactingStick = false;
                }
            }
            if(ctu) CtuBefore();
            strideUpdate();
            if(ReadingForce)SnapshotStride();
            handsUpdate();
            if(ctu) CtuAfter(primary);
        }
    }
}
