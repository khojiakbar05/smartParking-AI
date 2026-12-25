
"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import {
  LayoutDashboard,
  Camera,
  ChartNoAxesCombined,
  ParkingSquare,
  CarFront,
} from "lucide-react";

const navigation = [
  { label: "Overview", href: "/", icon: LayoutDashboard },
  { label: "Parking Lots", href: "/parking-lots", icon: ParkingSquare },
  { label: "Live Cameras", href: "/cameras", icon: Camera },
  { label: "Analytics", href: "/analytics", icon: ChartNoAxesCombined },
];

export default function Sidebar() {
  const pathname = usePathname();

  return (
    <aside className="sidebar">
      <Link href="/" className="sidebar-brand">
        <div className="brand-icon">
          <CarFront size={23} />
        </div>
        <div className="brand-copy">
          <strong>SmartParking</strong>
          <span>AI MANAGEMENT</span>
        </div>
      </Link>

      <div className="sidebar-section-label">WORKSPACE</div>

      <nav className="sidebar-nav">
        {navigation.map(({ label, href, icon: Icon }) => {
          const active =
            href === "/"
              ? pathname === "/"
              : pathname.startsWith(href);

          return (
            <Link
              href={href}
              key={href}
              className={`nav-link${active ? " active" : ""}`}
              aria-current={active ? "page" : undefined}
            >
              <Icon size={19} strokeWidth={1.8} />
              <span>{label}</span>
              {label === "Live Cameras" && (
                <span className="nav-live-dot" />
              )}
            </Link>
          );
        })}
      </nav>

      <div className="sidebar-bottom">
        <div className="sidebar-version">
          <span className="version-indicator" />
          <span>SmartParking AI</span>
          <span className="version-number">v1.0</span>
        </div>
      </div>
    </aside>
  );
}
