package org.futo.voiceinput.shared.personalization

import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow

/**
 * The single owner of the voice profile. Every change goes through [update], which runs the
 * transform on the latest state under a lock and persists before publishing, so concurrent
 * writers (settings UI, training session, background learning) can never overwrite each other's
 * changes with a stale copy.
 *
 * [generation] increases on every [reset]. Long-running background work records the generation
 * when it starts and uses [updateIfGeneration], so results computed from data the user has since
 * deleted are dropped instead of being written back.
 *
 * Pure Kotlin (persistence is injected) so it can be unit tested.
 */
class ProfileRepository(
    initial: VoiceProfile,
    private val persist: (VoiceProfile) -> Unit,
    private val deleteAudio: (String) -> Unit
) {
    private val lock = Any()
    private val _state = MutableStateFlow(initial)

    /** Observe this from UI instead of keeping a private copy. */
    val state: StateFlow<VoiceProfile> = _state.asStateFlow()

    @Volatile
    var generation: Long = 0L
        private set

    val current: VoiceProfile get() = _state.value

    /**
     * Atomically transforms the latest profile. If persisting fails, nothing changes and the
     * exception propagates.
     */
    fun update(transform: (VoiceProfile) -> VoiceProfile): VoiceProfile = synchronized(lock) {
        val next = transform(_state.value)
        if (next !== _state.value) {
            persist(next)
            _state.value = next
        }
        next
    }

    /** Like [update], but does nothing (returns null) if a reset happened since [expectedGeneration]. */
    fun updateIfGeneration(expectedGeneration: Long, transform: (VoiceProfile) -> VoiceProfile): VoiceProfile? =
        synchronized(lock) {
            if (generation != expectedGeneration) null else update(transform)
        }

    /** Runs [block] under the profile lock if no reset happened since [expectedGeneration]. */
    fun <T> withGeneration(expectedGeneration: Long, block: () -> T): T? = synchronized(lock) {
        if (generation != expectedGeneration) null else block()
    }

    /** Removes samples (and their audio) and rebuilds what was learned from them. */
    fun deleteSamples(predicate: (TrainingSample) -> Boolean): VoiceProfile = synchronized(lock) {
        val doomed = _state.value.samples.filter(predicate)
        val next = update { p -> PersonalizationEngine.rebuild(p.copy(samples = p.samples - doomed.toSet())) }
        doomed.forEach { s -> s.audioFile?.let(deleteAudio) }
        next
    }

    /** Deletes everything and invalidates in-flight background work. */
    fun reset(): VoiceProfile = synchronized(lock) {
        generation++
        val old = _state.value
        persist(VoiceProfile())
        _state.value = VoiceProfile()
        old.samples.forEach { s -> s.audioFile?.let(deleteAudio) }
        _state.value
    }
}
