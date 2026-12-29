using System;
using System.Collections.Generic;
using Unity.Netcode;
using UnityEngine;
using static UnityEngine.Mathf;

namespace PhlSandbox
{
    // Physics.Simulate does not run the player/network or pad tween clocks.
    // Apply the same movement inputs and pad endpoints on the manual clock.
    sealed partial class Rink
    {
        readonly bool goalie;
        NetworkVariable<bool> down,braking,leftPad,rightPad;
        Pad left,right;
        float dashAge,dashDuration,dashDrag,dashCost,dashSpeed;
        int dashSide;
        internal int DashCount { get; private set; }
        internal bool Sliding=>body.IsSliding;

        sealed class Pad
        {
            readonly PlayerLegPad pad;
            readonly float duration;
            readonly Action updatePad;
            readonly IDictionary<PlayerLegPadState,Transform> poses;
            PlayerLegPadState state;
            Vector3 from, padShift;
            Quaternion rotation;
            float age;
            internal Pad(PlayerLegPad pad)
            {
                this.pad=pad;
                duration=Max(.01f,Get<float>(pad,"transitionDuration"));
                poses=Get<IDictionary<PlayerLegPadState,Transform>>(pad,"positions");
                state=PlayerLegPadState.Idle;
                age=duration;
                updatePad=Tick(pad,"Update");
            }
            internal void Step(bool low,bool extended,float dt)
            {
                var to=!low?PlayerLegPadState.Idle:
                    extended?PlayerLegPadState.ButterflyExtended:PlayerLegPadState.Butterfly;
                if(to!=state)
                {
                    bool push=state==PlayerLegPadState.Butterfly && extended;
                    from=push?poses[state].localPosition:Get<Vector3>(pad,"localPosition");
                    rotation=push?poses[state].localRotation:Get<Quaternion>(pad,"localRotation");
                    padShift=PadShift(pad,to); state=to;age=0;
                    Set(pad,"state",state);
                }
                if(age<duration)
                {
                    age+=dt;
                    float x=Clamp01(age/duration);
                    x=x*(2-x); // default easing of the game's pad translation
                    Set(pad,"localPosition",Vector3.Lerp(from,poses[state].localPosition+padShift,x));
                    Set(pad,"localRotation",Quaternion.Slerp(rotation,poses[state].localRotation,x));
                }
                updatePad();
            }
        }
        void BindEdges()
        {
            down=Get<NetworkVariable<bool>>(body,"isSliding");
            braking=Get<NetworkVariable<bool>>(body,"isStopping");
            leftPad=Get<NetworkVariable<bool>>(body,"isExtendedLeft");
            rightPad=Get<NetworkVariable<bool>>(body,"isExtendedRight");
            if(!goalie)return;
            dashDuration=Get<float>(body,"dashDragTime");
            dashDrag=Get<float>(body,"dashDrag");
            dashCost=Get<float>(body,"dashStaminaDrain");
            dashSpeed=Get<float>(body,"dashVelocity");
            left=new Pad(body.PlayerMesh.PlayerLegPadLeft);
            right=new Pad(body.PlayerMesh.PlayerLegPadRight);
        }
        internal void Dash(int side)
        {
            if(!goalie || !Sliding || !Get<bool>(body,"canDash") || stamina<dashCost ||
               !MayDash(side))return;
            // Only the Lawly input brain can request this goalie action.
            // Same impulse and charge as PlayerBody.Dash, without network
            // messages or a realtime tween in an offline physics process.
            body.Rigidbody.AddForce(body.transform.right*side*dashSpeed,ForceMode.VelocityChange);
            stamina=Max(0,stamina-dashCost);
            body.HasDashed=true;dashAge=0;dashSide=side;DashCount++;
        }
        void PrepareEdges()
        {
            bool slide=input.SlideInput.ServerValue && body.IsGrounded;
            bool stop=input.StopInput.ServerValue && body.IsGrounded;
            // ApplyInputs reads server flags. The offline body is unspawned,
            // so there are no NetworkVariable writes to broadcast.
            if(slide!=down.Value)down.Reset(slide);
            if(stop!=braking.Value)braking.Reset(stop);
            if(!goalie)return;
            if(!slide || dashAge>=dashDuration)body.HasDashed=false;
            body.HasDashExtended=slide && sinceDash<extendUntil;
            bool l=slide && (body.HasDashExtended ? dashSide>0 : input.ExtendLeftInput.ServerValue);
            bool r=slide && (body.HasDashExtended ? dashSide<0 : input.ExtendRightInput.ServerValue);
            if(l!=leftPad.Value)leftPad.Reset(l);
            if(r!=rightPad.Value)rightPad.Reset(r);
            left.Step(slide,l,dt);right.Step(slide,r,dt);
        }
        void ApplyEdges()
        {
            bool slide=Sliding;
            var m=body.Movement;
            m.AmbientDrag=body.IsStopping?Config.StopDrag:slide?(goalie?Config.GoalieSlideDrag:Config.SlideDrag):0;
            body.VelocityLean.UseWorldLinearVelocity=slide;
            if(slide)
            {
                m.TurnMultiplier=slideMultiplier;
                body.Hover.TargetDistance=slideHeight;
                body.VelocityLean.AngularIntensity*=.5f;
                body.VelocityLean.Inverted=false;
            }
            if(slide || body.IsStopping)body.Skate.Intensity=0;
            if(!goalie)return;
            var tr=body.transform;
            body.MovementDirection.localRotation=Quaternion.FromToRotation(tr.forward,
                VectorMath.Vector3Slerp3(-tr.right,tr.forward,tr.right,body.Laterality));
            if(body.HasDashed)
            {
                m.AmbientDrag=dashDrag*Clamp01(1-dashAge/dashDuration);
                dashAge+=dt;
            }
        }
    }
}
