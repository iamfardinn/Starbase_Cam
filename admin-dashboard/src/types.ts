// Shared TypeScript types for the dashboard

export interface AttendanceRecord {
  erp_emp_code: string
  full_name: string
  branch_name: string
  work_date: string
  first_in: string
  last_out: string
  total_detections: number
}

export interface Employee {
  id: number
  erp_emp_code: string
  full_name: string
  branch_name: string
  is_active: boolean
  embedding_count: number
}

export interface FlaggedReview {
  id: number
  suggested_employee_id: number | null
  camera_id: string
  confidence: number
  snapshot_path: string
  status: string
  captured_at: string
  erp_emp_code: string | null
  full_name: string | null
  branch_name: string | null
  snapshot_url: string | null
}

export type Tab = 'attendance' | 'enrollment' | 'reviews'

export const BRANCHES = [
  'Starbase Dhaka',
  'Coal and Coffee',
  'Skyfall',
  'Data Sis Limited',
] as const

export type Branch = (typeof BRANCHES)[number]

