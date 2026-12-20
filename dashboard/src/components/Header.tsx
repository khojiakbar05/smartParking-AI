"use client";

import {
  Bell,
  Search,
  ChevronDown,
  CalendarDays,
  Menu,
} from "lucide-react";

export default function Header() {
  return (
    <header className="dashboard-header">
      <div className="header-left">
        <button className="mobile-menu" aria-label="Open menu">
          <Menu size={21} />
        </button>
        <div>
          <div className="breadcrumb">Workspace / Dashboard</div>
          <h1>Overview</h1>
        </div>
      </div>

      <div className="header-actions">
        <div className="header-date">
          <CalendarDays size={16} />
          <span>Live monitoring</span>
        </div>

        <button className="header-icon-button" aria-label="Search">
          <Search size={19} />
        </button>

        <button
          className="header-icon-button notification-button"
          aria-label="Notifications"
        >
          <Bell size={19} />
          <span className="notification-dot" />
        </button>

        <div className="header-divider" />

        <button className="profile-button">
          <div className="profile-avatar">SP</div>
          <div className="profile-info">
            <strong>Administrator</strong>
            <span>System Admin</span>
          </div>
          <ChevronDown size={16} />
        </button>
      </div>
    </header>
  );
}