import {
  CarFront,
  ParkingSquare,
  CircleParking,
  Activity,
  MoreHorizontal,
  Clock3,
  Video,
  Cpu,
} from "lucide-react";

import Sidebar from "@/components/Sidebar";
import Header from "@/components/Header";
import LiveCamera from "@/components/LiveCamera";

const stats = [
  {
    title: "Total Parking Slots",
    value: "—",
    detail: "Registered parking spaces",
    icon: ParkingSquare,
    color: "blue",
  },
  {
    title: "Available Slots",
    value: "—",
    detail: "Currently available",
    icon: CircleParking,
    color: "green",
  },
  {
    title: "Occupied Slots",
    value: "—",
    detail: "Currently occupied",
    icon: CarFront,
    color: "orange",
  },
  {
    title: "Detected Vehicles",
    value: "—",
    detail: "Latest pipeline snapshot",
    icon: Activity,
    color: "purple",
  },
];

export default function DashboardPage() {
  return (
    <div className="dashboard-shell">
      <Sidebar />

      <main className="dashboard-main">
        <Header />

        <div className="dashboard-content">
          <section className="welcome-section">
            <div>
              <h2>Parking Dashboard</h2>
              <p>
                Monitor your parking infrastructure and AI detection system
                in real time.
              </p>
            </div>

            <div className="connection-status">
              <span className="status-pulse" />
              <span>Connecting to system...</span>
            </div>
          </section>

          <section className="stats-grid">
            {stats.map(({ title, value, detail, icon: Icon, color }) => (
              <article className="stat-card" key={title}>
                <div className="stat-card-top">
                  <div className={`stat-icon ${color}`}>
                    <Icon size={21} />
                  </div>
                  <button
                    className="card-more-button"
                    aria-label={`More options for ${title}`}
                  >
                    <MoreHorizontal size={20} />
                  </button>
                </div>

                <div className="stat-value">{value}</div>
                <div className="stat-title">{title}</div>
                <div className="stat-detail">{detail}</div>
              </article>
            ))}
          </section>

          <section className="camera-section" aria-label="Live parking camera">
            <LiveCamera />
          </section>

          <section className="dashboard-grid">
            <article className="panel parking-panel">
              <div className="panel-heading">
                <div>
                  <h3>Parking Overview</h3>
                  <p>Live status of individual parking slots</p>
                </div>
                <span className="panel-tag">LIVE</span>
              </div>

              <div className="parking-empty-state">
                <div className="empty-icon">
                  <ParkingSquare size={27} />
                </div>
                <strong>Waiting for parking data</strong>
                <span>
                  Parking slot information will appear when the AI pipeline
                  connects.
                </span>
              </div>

              <div className="parking-legend">
                <span><i className="legend-dot available" /> Available</span>
                <span><i className="legend-dot occupied" /> Occupied</span>
                <span><i className="legend-dot unknown" /> Unknown</span>
              </div>
            </article>

            <article className="panel analytics-panel">
              <div className="panel-heading">
                <div>
                  <h3>Parking Distribution</h3>
                  <p>Current slot status breakdown</p>
                </div>
                <button className="card-more-button" aria-label="More options">
                  <MoreHorizontal size={20} />
                </button>
              </div>

              <div className="analytics-empty-state">
                <div className="empty-chart">
                  <Activity size={27} />
                </div>
                <strong>No snapshot available</strong>
                <span>
                  Distribution will be calculated from live parking data.
                </span>
              </div>
            </article>
          </section>

          <section className="dashboard-grid bottom-grid">
            <article className="panel activity-panel">
              <div className="panel-heading">
                <div>
                  <h3>Recent Activity</h3>
                  <p>Latest system events</p>
                </div>
                <Clock3 size={19} className="muted-icon" />
              </div>

              <div className="activity-empty">
                No recent events available.
              </div>
            </article>

            <article className="panel health-panel">
              <div className="panel-heading">
                <div>
                  <h3>System Health</h3>
                  <p>Infrastructure status</p>
                </div>
                <span className="health-waiting">Checking</span>
              </div>

              <div className="health-item">
                <div className="health-item-icon"><Cpu size={18} /></div>
                <div className="health-item-copy">
                  <strong>AI Pipeline</strong>
                  <span>Waiting for status</span>
                </div>
                <span className="health-indicator pending" />
              </div>

              <div className="health-item">
                <div className="health-item-icon"><Video size={18} /></div>
                <div className="health-item-copy">
                  <strong>Camera</strong>
                  <span>Waiting for status</span>
                </div>
                <span className="health-indicator pending" />
              </div>

              <div className="health-item">
                <div className="health-item-icon"><Activity size={18} /></div>
                <div className="health-item-copy">
                  <strong>Backend API</strong>
                  <span>Waiting for connection</span>
                </div>
                <span className="health-indicator pending" />
              </div>
            </article>
          </section>

          <footer className="dashboard-footer">
            <span>SmartParking AI</span>
            <span>Real-time intelligent parking management</span>
          </footer>
        </div>
      </main>
    </div>
  );
}
