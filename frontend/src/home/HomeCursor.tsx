import { useEffect, useRef } from "react";

export function HomeCursor() {
  const cursorRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const root = document.querySelector<HTMLElement>(".dw-home");
    const cursor = cursorRef.current;
    if (!root || !cursor || !window.matchMedia("(pointer: fine)").matches) return;

    document.documentElement.classList.add("dw-custom-cursor");
    let x = -100;
    let y = -100;
    let targetX = x;
    let targetY = y;
    let raf = 0;
    const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

    const resetMagnets = () => {
      root.querySelectorAll<HTMLElement>(".dw-magnetic").forEach((button) => {
        button.style.setProperty("--mag-x", "0px");
        button.style.setProperty("--mag-y", "0px");
      });
    };

    const animate = () => {
      const easing = reducedMotion ? 1 : 0.19;
      x += (targetX - x) * easing;
      y += (targetY - y) * easing;
      cursor.style.transform = `translate3d(${x}px, ${y}px, 0) scale(${cursor.dataset.hover === "true" ? 1.65 : 1})`;
      raf = requestAnimationFrame(animate);
    };

    const onPointerMove = (event: PointerEvent) => {
      if (event.pointerType === "touch") return;
      targetX = event.clientX;
      targetY = event.clientY;
      cursor.dataset.visible = "true";

      if (reducedMotion) {
        x = targetX;
        y = targetY;
      }

      if (!reducedMotion) {
        root.querySelectorAll<HTMLElement>(".dw-magnetic").forEach((button) => {
          const rect = button.getBoundingClientRect();
          const dx = event.clientX - (rect.left + rect.width / 2);
          const dy = event.clientY - (rect.top + rect.height / 2);
          const distance = Math.hypot(dx, dy);
          const pull = distance < 112 ? 0.16 : 0;
          button.style.setProperty("--mag-x", `${dx * pull}px`);
          button.style.setProperty("--mag-y", `${dy * pull}px`);
        });
      }
    };

    const onPointerOver = (event: PointerEvent) => {
      const target = event.target;
      cursor.dataset.hover = target instanceof Element && !!target.closest("a, button, [role='button']") ? "true" : "false";
    };

    const onPointerLeave = () => {
      cursor.dataset.visible = "false";
      cursor.dataset.hover = "false";
      resetMagnets();
    };

    root.addEventListener("pointermove", onPointerMove);
    root.addEventListener("pointerover", onPointerOver);
    root.addEventListener("pointerleave", onPointerLeave);
    window.addEventListener("blur", onPointerLeave);
    raf = requestAnimationFrame(animate);

    return () => {
      cancelAnimationFrame(raf);
      root.removeEventListener("pointermove", onPointerMove);
      root.removeEventListener("pointerover", onPointerOver);
      root.removeEventListener("pointerleave", onPointerLeave);
      window.removeEventListener("blur", onPointerLeave);
      resetMagnets();
      document.documentElement.classList.remove("dw-custom-cursor");
    };
  }, []);

  return (
    <div ref={cursorRef} className="dw-cursor" aria-hidden="true">
      <svg viewBox="0 0 32 32" focusable="false">
        <path d="M16 1.5 19.9 11l10.6 1-8 7.1 2.4 10.3L16 24 7.1 29.4l2.4-10.3-8-7.1 10.6-1L16 1.5Z" />
      </svg>
    </div>
  );
}
