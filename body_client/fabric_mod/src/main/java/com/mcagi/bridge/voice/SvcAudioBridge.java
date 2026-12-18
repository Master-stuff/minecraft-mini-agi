package com.mcagi.bridge.voice;

import com.mcagi.bridge.McAgiBridgeMod;
import de.maxhenkel.voicechat.api.VoicechatApi;
import de.maxhenkel.voicechat.api.VoicechatPlugin;
import de.maxhenkel.voicechat.api.events.ClientReceiveSoundEvent;
import de.maxhenkel.voicechat.api.events.EventRegistration;
import de.maxhenkel.voicechat.api.events.MergeClientSoundEvent;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.UUID;

/**
 * Simple Voice Chat client plugin providing strict audio isolation & <1 ms outgoing flush.
 */
public class SvcAudioBridge implements VoicechatPlugin {
    private static final int FRAME_SAMPLES = 960; // 20 ms at 48 kHz mono
    private static final int RING_CAPACITY = 48000 * 4; // 4 seconds headroom
    private static final short[] RING = new short[RING_CAPACITY];
    private static int readIdx = 0;
    private static int writeIdx = 0;
    private static int bufferedSamples = 0;
    private static final Object RING_LOCK = new Object();

    @Override
    public String getPluginId() {
        return McAgiBridgeMod.MOD_ID;
    }

    @Override
    public void initialize(VoicechatApi api) {
        McAgiBridgeMod.LOGGER.info("SVC VoicechatPlugin initialized for {}", getPluginId());
    }

    @Override
    public void registerEvents(EventRegistration registration) {
        registration.registerEvent(ClientReceiveSoundEvent.EntitySound.class, this::onEntitySound);
        registration.registerEvent(MergeClientSoundEvent.class, this::onMergeClientSound);
    }

    private void onEntitySound(ClientReceiveSoundEvent.EntitySound event) {
        short[] raw = event.getRawAudio();
        if (raw == null || raw.length == 0) {
            return;
        }
        UUID speakerId = event.getEntityId();
        ByteBuffer pcmBytes = ByteBuffer.allocate(raw.length * 2).order(ByteOrder.LITTLE_ENDIAN);
        for (short s : raw) {
            pcmBytes.putShort(s);
        }
        McAgiBridgeMod.ipc().sendIncomingVoicePcm(
            System.nanoTime(),
            speakerId != null ? speakerId : new UUID(0L, 0L),
            0.0f,
            pcmBytes.array()
        );
    }

    private void onMergeClientSound(MergeClientSoundEvent event) {
        short[] chunk = popFrame();
        if (chunk != null) {
            event.mergeAudio(chunk);
        }
    }

    public static void enqueueOutgoingPcm(byte[] pcm48LeBytes) {
        int sampleCount = pcm48LeBytes.length / 2;
        if (sampleCount <= 0) {
            return;
        }
        ByteBuffer bb = ByteBuffer.wrap(pcm48LeBytes).order(ByteOrder.LITTLE_ENDIAN);
        synchronized (RING_LOCK) {
            for (int i = 0; i < sampleCount; i++) {
                short s = bb.getShort();
                if (bufferedSamples == RING_CAPACITY) {
                    readIdx = (readIdx + 1) % RING_CAPACITY;
                    bufferedSamples--;
                }
                RING[writeIdx] = s;
                writeIdx = (writeIdx + 1) % RING_CAPACITY;
                bufferedSamples++;
            }
        }
    }

    public static void flushOutgoing() {
        synchronized (RING_LOCK) {
            readIdx = 0;
            writeIdx = 0;
            bufferedSamples = 0;
        }
    }

    private static short[] popFrame() {
        synchronized (RING_LOCK) {
            if (bufferedSamples == 0) {
                return null;
            }
            int toRead = Math.min(FRAME_SAMPLES, bufferedSamples);
            short[] out = new short[FRAME_SAMPLES];
            for (int i = 0; i < toRead; i++) {
                out[i] = RING[readIdx];
                readIdx = (readIdx + 1) % RING_CAPACITY;
            }
            bufferedSamples -= toRead;
            return out;
        }
    }
}
