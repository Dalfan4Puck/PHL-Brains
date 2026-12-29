using System;
using System.IO;
using UnityEngine;

namespace PhlSandbox
{
    // Diagnostics only. These numbers never enter a deployed observation.
    sealed class Impact : MonoBehaviour
    {
        internal float bar,post,blade;
        internal Vector3 point,normal;
        internal void Clear()
        {
            bar=post=blade=0;
            point=normal=Vector3.zero;
        }
        internal static bool Upright(Collider c)
        {
            var s=c.bounds.size;
            return c.gameObject.layer==11 && s.y>.9f && s.x<.32f && s.z<.32f;
        }
        internal static bool Header(Collider c)
        {
            var s=c.bounds;
            return c.gameObject.layer==11 && s.center.y>1f &&
                   s.size.x>1.8f && s.size.y<.32f && s.size.z<.32f;
        }
        void OnCollisionEnter(Collision c)=>Hit(c);
        void OnCollisionStay(Collision c)=>Hit(c);
        void Hit(Collision c)
        {
            if(c.contactCount==0 || c.impulse.sqrMagnitude<=1e-6f)return;
            float v=c.impulse.magnitude;
            var q=c.GetContact(0);
            if(Header(c.collider)){bar+=v;point=q.point;}
            else if(Upright(c.collider)){post+=v;point=q.point;}
            else if(c.collider.CompareTag("Stick Blade"))
            {
                blade+=v;
                normal=q.normal;
                if(Vector3.Dot(normal,transform.position-q.point)<0)normal=-normal;
            }
        }
    }
}
