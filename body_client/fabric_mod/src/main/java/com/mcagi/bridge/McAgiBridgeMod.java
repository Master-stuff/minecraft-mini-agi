package com.mcagi.bridge;

import com.mcagi.bridge.gl.PboFrameCapturer;
import com.mcagi.bridge.input.VirtualHidController;
import com.mcagi.bridge.ipc.ShmSocketBridge;
import com.mcagi.bridge.voice.SvcAudioBridge;
import net.fabricmc.api.ClientModInitializer;
import net.fabricmc.fabric.api.client.event.lifecycle.v1.ClientTickEvents;
import net.minecraft.client.Minecraft;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

/**
 * Client-side strictly human-like Sensory-Motor Bridge for Minecraft 1.21.11.
 */
public class McAgiBridgeMod implements ClientModInitializer {
    public static final String MOD_ID = "mc_agi_bridge";
    public static final Logger LOGGER = LoggerFactory.getLogger(MOD_ID);

    private static final ShmSocketBridge IPC = new ShmSocketBridge();
    private static final VirtualHidController HID = new VirtualHidController();
    private static final PboFrameCapturer CAPTURER = new PboFrameCapturer(IPC);

    public static ShmSocketBridge ipc() {
        return IPC;
    }

    public static VirtualHidController hid() {
        return HID;
    }

    public static PboFrameCapturer capturer() {
        return CAPTURER;
    }

    @Override
    public void onInitializeClient() {
        LOGGER.info("Initializing MC AGI Sensory-Motor Bridge (1.21.11)");
        IPC.start(HID, SvcAudioBridge::flushOutgoing, SvcAudioBridge::enqueueOutgoingPcm);

        ClientTickEvents.END_CLIENT_TICK.register(client -> {
            if (client.player != null) {
                HID.applyTick(client);
            }
        });
    }
}
