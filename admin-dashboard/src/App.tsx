import { useState } from 'react'
import { Tab } from './types'
import LiveAttendance from './tabs/LiveAttendance'
import StaffEnrollment from './tabs/StaffEnrollment'
import FlaggedReviews from './tabs/FlaggedReviews'

const TABS: { id: Tab; label: string; icon: string }[] = [
  { id: 'attendance', label: 'Live Attendance', icon: '📋' },
  { id: 'enrollment', label: 'Staff Enrollment', icon: '👤' },
  { id: 'reviews', label: 'Flagged Reviews', icon: '🔍' },
]

export default function App() {
  const [activeTab, setActiveTab] = useState<Tab>('attendance')

  return (
    <div className="min-h-screen flex flex-col">
      {/* Header */}
      <header className="bg-gray-900 border-b border-gray-800 px-6 py-4 flex items-center gap-4">
        <div className="flex items-center gap-3">
          <span className="text-2xl">🛰️</span>
          <div>
            <h1 className="text-lg font-bold text-white leading-tight">
              Starbase Vision Attendance
            </h1>
            <p className="text-xs text-gray-400">Automated Face Recognition System</p>
          </div>
        </div>
        <div className="ml-auto flex items-center gap-2">
          <span className="inline-flex items-center gap-1.5 bg-green-900/40 text-green-400 text-xs px-2.5 py-1 rounded-full border border-green-800">
            <span className="w-1.5 h-1.5 rounded-full bg-green-400 animate-pulse" />
            Live
          </span>
        </div>
      </header>

      {/* Tab Bar */}
      <nav className="bg-gray-900 border-b border-gray-800 px-6">
        <div className="flex gap-1">
          {TABS.map((t) => (
            <button
              key={t.id}
              onClick={() => setActiveTab(t.id)}
              className={`flex items-center gap-2 px-4 py-3 text-sm font-medium border-b-2 transition-colors ${
                activeTab === t.id
                  ? 'border-blue-500 text-blue-400'
                  : 'border-transparent text-gray-400 hover:text-gray-200 hover:border-gray-600'
              }`}
            >
              <span>{t.icon}</span>
              {t.label}
            </button>
          ))}
        </div>
      </nav>

      {/* Content */}
      <main className="flex-1 p-6">
        {activeTab === 'attendance' && <LiveAttendance />}
        {activeTab === 'enrollment' && <StaffEnrollment />}
        {activeTab === 'reviews' && <FlaggedReviews />}
      </main>
    </div>
  )
}

