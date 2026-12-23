// CBv2EngineWorkInterval.swift
//
// warm-001 (lever 7): the engine thread's host phase between GPU rounds.
// The engine queue already runs at `.userInteractive` on main
// (`EngineLoopV2.engineQoS`, `DARKBLOOM_CBV2_ENGINE_QOS=initiated` reverts).
// Added here: each engine step joins an OS work interval (an audio work interval from
//   AudioToolbox's `AudioWorkIntervalCreate`, resolved with dlsym), with a work
//   period from the step start and again from the MTP acceptance readback, so
//   the scheduler keeps the thread on a performance core at full clock.
//   `DARKBLOOM_CBV2_ENGINE_WORK_INTERVAL=0` turns it off; any lookup, creation
//   or join failure leaves it off (the hooks then do nothing).
//   `DARKBLOOM_CBV2_ENGINE_WORK_INTERVAL_MS` sets the period deadline (default 4).
// Scheduling only: no value, order of work or lock changes.
// Precedent: kaankolcu 5680a616 (bonsai, +0.96 %), e-man07 723ea15e (muse, ~+0.4 %).

import Darwin
import Foundation

final class CBv2EngineWorkInterval: @unchecked Sendable {
    private static func flag(_ key: String) -> String? {
        ProcessInfo.processInfo.environment[key]?
            .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
    }

    private typealias CreateFn = @convention(c) (
        UnsafePointer<CChar>, UInt32, OpaquePointer?
    ) -> OpaquePointer?
    private typealias JoinFn = @convention(c) (OpaquePointer, UnsafeMutableRawPointer) -> Int32
    private typealias LeaveFn = @convention(c) (OpaquePointer, UnsafeMutableRawPointer) -> Void
    private typealias StartFn = @convention(c) (OpaquePointer, UInt64, UInt64, OpaquePointer?)
        -> Int32
    private typealias FinishFn = @convention(c) (OpaquePointer, OpaquePointer?) -> Int32

    /// nil when off or unavailable.
    static let shared: CBv2EngineWorkInterval? = make()

    private let group: OpaquePointer
    private let join: JoinFn
    private let leave: LeaveFn
    private let start: StartFn
    private let finish: FinishFn
    private let periodTicks: UInt64
    // One object for every engine loop of the process, and each loop has a queue of its own: while one loop replaces another, two threads
    // can be in a step at the same time. The interval belongs to the thread that joined, from its `enterStep` to its `exitStep`; a step that
    // finds it taken runs without it and the next one asks again. `lock` guards `owner`; the token and the period are the owner's alone.
    private let lock = NSLock()
    private var owner: pthread_t?
    private let token = UnsafeMutableRawPointer.allocate(byteCount: 64, alignment: 16)
    private var periodOpen = false

    private init(
        group: OpaquePointer, join: JoinFn, leave: LeaveFn, start: StartFn, finish: FinishFn,
        periodTicks: UInt64
    ) {
        self.group = group
        self.join = join
        self.leave = leave
        self.start = start
        self.finish = finish
        self.periodTicks = periodTicks
    }

    private static func make() -> CBv2EngineWorkInterval? {
        if ["0", "false", "off", "no"].contains(flag("DARKBLOOM_CBV2_ENGINE_WORK_INTERVAL") ?? "") {
            return nil
        }
        guard
            let audio = dlopen(
                "/System/Library/Frameworks/AudioToolbox.framework/AudioToolbox", RTLD_LAZY),
            let create = dlsym(audio, "AudioWorkIntervalCreate"),
            let join = dlsym(UnsafeMutableRawPointer(bitPattern: -2), "os_workgroup_join"),
            let leave = dlsym(UnsafeMutableRawPointer(bitPattern: -2), "os_workgroup_leave"),
            let start = dlsym(
                UnsafeMutableRawPointer(bitPattern: -2), "os_workgroup_interval_start"),
            let finish = dlsym(
                UnsafeMutableRawPointer(bitPattern: -2), "os_workgroup_interval_finish")
        else { return nil }
        // OS_CLOCK_MACH_ABSOLUTE_TIME = 32.
        guard
            let group = unsafeBitCast(create, to: CreateFn.self)(
                "com.eigen.cbv2.engine", 32, nil)
        else { return nil }
        let ms = Double(flag("DARKBLOOM_CBV2_ENGINE_WORK_INTERVAL_MS") ?? "").flatMap {
            $0 > 0 && $0 <= 100 ? $0 : nil
        } ?? 4
        var timebase = mach_timebase_info_data_t()
        mach_timebase_info(&timebase)
        let nanos = ms * 1_000_000
        let ticks = UInt64(nanos * Double(timebase.denom) / Double(max(timebase.numer, 1)))
        return CBv2EngineWorkInterval(
            group: group, join: unsafeBitCast(join, to: JoinFn.self),
            leave: unsafeBitCast(leave, to: LeaveFn.self),
            start: unsafeBitCast(start, to: StartFn.self),
            finish: unsafeBitCast(finish, to: FinishFn.self), periodTicks: max(ticks, 1))
    }

    /// Top of an engine step: join and open a work period.
    func enterStep() {
        guard claim() else { return }
        token.initializeMemory(as: UInt8.self, repeating: 0, count: 64)
        // A join that fails (EALREADY: a member of a group this one doesn't nest with) holds for this step alone.
        guard join(group, token) == 0 else { return release() }
        openPeriod()
    }

    /// The host phase starts again (after the round's acceptance readback).
    func restartPeriod() {
        guard isOwner else { return }
        closePeriod()
        openPeriod()
    }

    /// End of the engine step: close the period and leave.
    func exitStep() {
        guard isOwner else { return }
        closePeriod()
        leave(group, token)
        release()
    }

    private func claim() -> Bool {
        lock.lock()
        defer { lock.unlock() }
        guard owner == nil else { return false }
        owner = pthread_self()
        return true
    }

    private func release() {
        lock.lock()
        defer { lock.unlock() }
        owner = nil
    }

    private var isOwner: Bool {
        lock.lock()
        defer { lock.unlock() }
        return owner.map { pthread_equal($0, pthread_self()) != 0 } ?? false
    }

    private func openPeriod() {
        let now = mach_absolute_time()
        periodOpen = start(group, now, now &+ periodTicks, nil) == 0
    }

    private func closePeriod() {
        if periodOpen { _ = finish(group, nil) }
        periodOpen = false
    }
}
