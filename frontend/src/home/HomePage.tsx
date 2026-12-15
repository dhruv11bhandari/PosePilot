import { useEffect, useRef } from "react";
import "./home.css";
import { StageMotionCanvas } from "./StageMotionCanvas";
import { CleanupGraphGraphic } from "./CleanupGraphGraphic";
import { HomeCursor } from "./HomeCursor";

interface Props {
  onEnterStudio: () => void;
  onLaunchDemo: () => void;
}

function CrescentEmblem() {
  return (
    <svg width="26" height="26" viewBox="0 0 28 28" aria-hidden="true">
      <defs>
        <linearGradient id="dwEmblemMoon" x1="0%" y1="0%" x2="100%" y2="100%">
          <stop offset="0%" stopColor="#ffffff" />
          <stop offset="100%" stopColor="#b9c8e8" />
        </linearGradient>
      </defs>
      <circle cx="14" cy="14" r="12.5" fill="rgba(17, 26, 52, 0.9)" stroke="rgba(240, 195, 109, 0.45)" />
      <path
        d="M15.8 6.4A7.6 7.6 0 1 0 21.6 19.2A6.3 6.3 0 1 1 15.8 6.4Z"
        fill="url(#dwEmblemMoon)"
      />
      <circle cx="19.5" cy="9.5" r="1.4" fill="#f0c36d" />
    </svg>
  );
}

export function HomePage({ onEnterStudio, onLaunchDemo }: Props) {
  const rootRef = useRef<HTMLDivElement>(null);

  // Fallback for browsers without CSS Scroll-Driven Animations (Modern Web Guidance)
  useEffect(() => {
    const root = rootRef.current;
    if (!root) return;
    if (
      CSS.supports("(animation-timeline: view()) and (animation-range: entry)") ||
      !window.matchMedia("(prefers-reduced-motion: no-preference)").matches
    ) {
      return;
    }

    const revealEls = Array.from(root.querySelectorAll<HTMLElement>(".dw-reveal"));
    revealEls.forEach((el) => el.setAttribute("data-visible", "false"));

    const observer = new IntersectionObserver(
      (entries) => {
        for (const entry of entries) {
          if (entry.isIntersecting) {
            entry.target.setAttribute("data-visible", "true");
            observer.unobserve(entry.target);
          }
        }
      },
      { threshold: 0.14 }
    );

    revealEls.forEach((el) => observer.observe(el));

    const parallaxEls = Array.from(root.querySelectorAll<HTMLElement>(".dw-parallax-layer"));
    const onScroll = () => {
      const vh = window.innerHeight || 1;
      for (const el of parallaxEls) {
        const rect = el.getBoundingClientRect();
        const progress = Math.max(0, Math.min(1, (vh - rect.top) / (vh + rect.height)));
        const offset = (progress - 0.5) * 44;
        el.style.transform = `translateY(${offset.toFixed(1)}px)`;
      }
    };
    window.addEventListener("scroll", onScroll, { passive: true });
    onScroll();

    return () => {
      observer.disconnect();
      window.removeEventListener("scroll", onScroll);
    };
  }, []);

  return (
    <div ref={rootRef} className="dw-home">
      <HomeCursor />
      <header className="dw-nav">
        <div className="dw-container dw-nav-inner">
          <a href="#top" className="dw-brand">
            <CrescentEmblem />
            <span>PosePilot</span>
          </a>

          <nav className="dw-nav-links" aria-label="Home sections">
            <a href="#pipeline">Pipeline</a>
            <a href="#cleanup">Motion Cleanup</a>
            <a href="#reel">Export</a>
          </nav>

          <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
            <button className="dw-btn-ghost dw-magnetic" onClick={onLaunchDemo}>
              Try demo
            </button>
            <button className="dw-btn-studio dw-magnetic" onClick={onEnterStudio}>
              Open studio →
            </button>
          </div>
        </div>
      </header>

      <main id="top">
        {/* Hero */}
        <section className="dw-hero">
          <div className="dw-hero-backdrop">
            <img
              className="dw-hero-img"
              src="/images/hero-moonlit-stage.webp"
              alt="Moonlit animation soundstage with crescent moon, starry sky, and articulated 3D character skeleton"
              width={1920}
              height={1080}
              fetchPriority="high"
              decoding="async"
            />
            <div className="dw-cloud-layer" aria-hidden="true" />
            <div className="dw-hero-scrim" aria-hidden="true" />
          </div>

          <div className="dw-container dw-hero-grid">
            <div>
              <h1 className="dw-hero-title">
                Turn a video into <em>3D motion.</em>
              </h1>

              <p className="dw-hero-copy">
                Upload a clip of one person. PosePilot tracks the movement, smooths the motion, and prepares an
                animation you can inspect and export for Blender and other 3D tools.
              </p>

              <div className="dw-hero-actions">
                <button className="dw-btn-studio dw-magnetic" onClick={onEnterStudio}>
                  Open studio →
                </button>
                <button className="dw-btn-ghost dw-magnetic" onClick={onLaunchDemo}>
                  Try a sample video
                </button>
              </div>
            </div>

            <StageMotionCanvas onLaunchDemo={onLaunchDemo} />
          </div>
        </section>

        {/* How it works */}
        <section id="pipeline" className="dw-section">
          <div className="dw-container">
            <div className="dw-section-head dw-reveal">
              <div>
                <h2 className="dw-section-title">From video to animation</h2>
              </div>
              <p className="dw-section-desc">
                PosePilot tracks body movement, smooths noisy frames, and builds an animation you can review
                before exporting.
              </p>
            </div>

            <div className="dw-cards">
              <article className="dw-card dw-reveal">
                <div className="dw-card-media">
                  <img
                    src="/images/stage-capture-plate.webp"
                    alt="Filmstrip of real dancer reference video with tracked 2D skeleton landmarks under a night sky"
                    width={1280}
                    height={720}
                    loading="lazy"
                    decoding="async"
                  />
                </div>
                <div className="dw-card-body">
                  <h3>Track the movement</h3>
                  <p>
                    Add a video with one clearly visible person. PosePilot follows the body through the clip and
                    turns the landmarks into a character skeleton.
                  </p>
                </div>
              </article>

              <article className="dw-card dw-reveal">
                <div className="dw-card-media">
                  <img
                    src="/images/rig-swing-ik.webp"
                    alt="Seven sequential 3D character poses across a moonlit studio grid with wrist and ankle motion arcs"
                    width={1280}
                    height={720}
                    loading="lazy"
                    decoding="async"
                  />
                </div>
                <div className="dw-card-body">
                  <h3>Clean up the motion</h3>
                  <p>
                    Reduce jitter, keep foot contact steadier, and compare the cleaned movement with the raw pose.
                  </p>
                </div>
              </article>

              <article className="dw-card dw-reveal">
                <div className="dw-card-media">
                  <img
                    src="/images/reel-theatrical-export.webp"
                    alt="Articulated character skeleton striding before a luminous crescent moon above twilight hills"
                    width={1280}
                    height={720}
                    loading="lazy"
                    decoding="async"
                  />
                </div>
                <div className="dw-card-body">
                  <h3>Export for your workflow</h3>
                  <p>
                    Preview the animation in 3D, then export GLB or BVH files for Blender and compatible tools.
                  </p>
                </div>
              </article>
            </div>
          </div>
        </section>

        {/* Motion cleanup */}
        <section id="cleanup" className="dw-section">
          <div className="dw-container dw-tech-grid">
            <div className="dw-reveal">
              <CleanupGraphGraphic />
            </div>

            <div className="dw-reveal">
              <h2 className="dw-section-title" style={{ marginBottom: 18 }}>
                Smooth movement while keeping its shape
              </h2>
              <div className="dw-spec-list">
                <div className="dw-spec-item">
                  <strong>Adaptive Smoothing Suite</strong>
                  <span>
                    Choose a smoothing method and adjust its strength, then reprocess the clip in the studio.
                  </span>
                </div>
                <div className="dw-spec-item">
                  <strong>Optional motion correction</strong>
                  <span>
                    An optional trained model can reduce single-camera jitter while preserving the timing of
                    larger movements.
                  </span>
                </div>
                <div className="dw-spec-item">
                  <strong>Before / After Studio Diagnostics</strong>
                  <span>
                    Compare the raw and processed motion and review stability before you export.
                  </span>
                </div>
              </div>
            </div>
          </div>
        </section>

        {/* Start */}
        <section id="reel" className="dw-finale">
          <div className="dw-container">
            <div className="dw-finale-wrapper dw-reveal">
              <div className="dw-finale-bg dw-parallax-layer">
                <img
                  src="/images/reel-theatrical-export.webp"
                  alt="Moonlit theatrical backdrop for PosePilot Studio entry"
                  width={1280}
                  height={720}
                  loading="lazy"
                  decoding="async"
                />
              </div>
              <div className="dw-finale-scrim" aria-hidden="true" />
              <div className="dw-finale-content">
                <h2 className="dw-section-title" style={{ marginBottom: 12 }}>
                  Start with a video
                </h2>
                <p className="dw-hero-copy" style={{ marginTop: 0 }}>
                  Use your own clip or try the sample video to see the tracking and 3D preview.
                </p>
                <div className="dw-hero-actions">
                  <button className="dw-btn-studio dw-magnetic" onClick={onEnterStudio}>
                    Open studio →
                  </button>
                  <button className="dw-btn-ghost dw-magnetic" onClick={onLaunchDemo}>
                    Try a sample video
                  </button>
                </div>
              </div>
            </div>

            <footer className="dw-footer">
              <span>PosePilot</span>
              <span>Video in. Animation out.</span>
            </footer>
          </div>
        </section>
      </main>
    </div>
  );
}
