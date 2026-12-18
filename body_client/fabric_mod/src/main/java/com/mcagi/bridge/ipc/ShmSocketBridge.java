package com.mcagi.bridge.ipc;

import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import com.mcagi.bridge.McAgiBridgeMod;
import com.mcagi.bridge.input.VirtualHidController;

import java.io.IOException;
import java.net.StandardProtocolFamily;
import java.net.UnixDomainSocketAddress;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.MappedByteBuffer;
import java.nio.channels.FileChannel;
import java.nio.channels.ServerSocketChannel;
import java.nio.channels.SocketChannel;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.UUID;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.function.Consumer;

/**
 * Zero-copy /dev/shm 3-slot frame ring (640x480) + Unix domain socket control/audio plane.
 */
public class ShmSocketBridge {
    public static final int SHM_SLOT_COUNT = 3;
    public static final int FRAME_WIDTH = 640;
    public static final int FRAME_HEIGHT = 480;
    public static final int RGB_BYTES = FRAME_WIDTH * FRAME_HEIGHT * 3;
    public static final int DEPTH_BYTES = FRAME_WIDTH * FRAME_HEIGHT * 4;
    public static final int SLOT_HEADER_SIZE = 64;
    public static final int SLOT_STRIDE_BYTES = SLOT_HEADER_SIZE + RGB_BYTES + DEPTH_BYTES;

    public static final byte MSG_FRAME_READY = 1;
    public static final byte MSG_SVC_RX_PCM = 2;
    public static final byte MSG_HID_ACTION = 3;
    public static final byte MSG_SVC_TX_PCM = 4;
    public static final byte MSG_CMD_FLUSH_AUDIO = 5;

    private final Path shmPath = Path.of(
        System.getenv().getOrDefault("MC_AGI_SHM_PATH", "/dev/shm/mc_agi_frames")
    );
    private final Path sockPath = Path.of(
        System.getenv().getOrDefault("MC_AGI_SOCK_PATH", "/tmp/mc_agi_ctrl.sock")
    );

    private MappedByteBuffer shmBuffer;
    private volatile SocketChannel activeClient;
    private final Object sendLock = new Object();
    private final AtomicBoolean running = new AtomicBoolean(false);
    private long seqCounter = 0;

    public void start(
        VirtualHidController hid,
        Runnable onAudioFlush,
        Consumer<byte[]> onOutgoingPcm
    ) {
        if (!running.compareAndSet(false, true)) {
            return;
        }
        initShm();
        Thread serverThread = new Thread(
            () -> runSocketServer(hid, onAudioFlush, onOutgoingPcm),
            "mc-agi-ipc-server"
        );
        serverThread.setDaemon(true);
        serverThread.start();
    }

    private void initShm() {
        try {
            if (shmPath.getParent() != null && Files.exists(shmPath.getParent())) {
                try (FileChannel ch = FileChannel.open(
                    shmPath,
                    StandardOpenOption.CREATE,
                    StandardOpenOption.READ,
                    StandardOpenOption.WRITE
                )) {
                    long totalSize = (long) SHM_SLOT_COUNT * SLOT_STRIDE_BYTES;
                    this.shmBuffer = ch.map(FileChannel.MapMode.READ_WRITE, 0, totalSize);
                    this.shmBuffer.order(ByteOrder.LITTLE_ENDIAN);
                    McAgiBridgeMod.LOGGER.info("Mapped SHM frame ring at {} ({} bytes)", shmPath, totalSize);
                }
            }
        } catch (Exception e) {
            McAgiBridgeMod.LOGGER.warn("SHM disabled (non-Linux or inaccessible {}): {}", shmPath, e.getMessage());
        }
    }

    private void runSocketServer(
        VirtualHidController hid,
        Runnable onAudioFlush,
        Consumer<byte[]> onOutgoingPcm
    ) {
        while (running.get()) {
            try {
                Files.deleteIfExists(sockPath);
                UnixDomainSocketAddress addr = UnixDomainSocketAddress.of(sockPath);
                try (ServerSocketChannel server = ServerSocketChannel.open(StandardProtocolFamily.UNIX)) {
                    server.bind(addr);
                    McAgiBridgeMod.LOGGER.info("Listening on Unix domain socket {}", sockPath);
                    while (running.get()) {
                        try {
                            SocketChannel client = server.accept();
                            this.activeClient = client;
                            McAgiBridgeMod.LOGGER.info("Python brain connected to IPC socket");
                            handleClient(client, hid, onAudioFlush, onOutgoingPcm);
                        } catch (Throwable clientErr) {
                            if (running.get()) {
                                McAgiBridgeMod.LOGGER.warn("IPC client session ended: {}", clientErr.getMessage());
                            }
                        }
                    }
                }
            } catch (Throwable serverErr) {
                if (running.get()) {
                    McAgiBridgeMod.LOGGER.warn("Unix IPC server error (retrying in 1s): {}", serverErr.getMessage());
                    try {
                        Thread.sleep(1000L);
                    } catch (InterruptedException ignored) {
                        Thread.currentThread().interrupt();
                        return;
                    }
                }
            }
        }
    }

    private void handleClient(
        SocketChannel client,
        VirtualHidController hid,
        Runnable onAudioFlush,
        Consumer<byte[]> onOutgoingPcm
    ) {
        ByteBuffer hdr = ByteBuffer.allocate(13).order(ByteOrder.LITTLE_ENDIAN);
        try (client) {
            while (running.get()) {
                hdr.clear();
                if (!readFully(client, hdr)) {
                    break;
                }
                hdr.flip();
                byte msgType = hdr.get();
                int length = hdr.getInt();
                long tsNs = hdr.getLong();
                if (length < 0 || length > 1024 * 1024) {
                    break;
                }
                ByteBuffer payload = ByteBuffer.allocate(length);
                if (!readFully(client, payload)) {
                    break;
                }
                byte[] bytes = payload.array();
                if (msgType == MSG_CMD_FLUSH_AUDIO) {
                    onAudioFlush.run();
                } else if (msgType == MSG_SVC_TX_PCM) {
                    onOutgoingPcm.accept(bytes);
                } else if (msgType == MSG_HID_ACTION) {
                    JsonObject obj = JsonParser.parseString(new String(bytes, StandardCharsets.UTF_8)).getAsJsonObject();
                    hid.enqueueActionJson(obj, tsNs);
                }
            }
        } catch (Exception e) {
            McAgiBridgeMod.LOGGER.debug("IPC client disconnected: {}", e.getMessage());
        } finally {
            if (this.activeClient == client) {
                this.activeClient = null;
            }
        }
    }

    private static boolean readFully(SocketChannel ch, ByteBuffer dst) throws IOException {
        while (dst.hasRemaining()) {
            int n = ch.read(dst);
            if (n < 0) {
                return false;
            }
        }
        return true;
    }

    public int writeFrameSlot(
        long timestampNs,
        float x,
        float y,
        float z,
        float yawDeg,
        float pitchDeg,
        float fovDeg,
        float nearPlane,
        float farPlane,
        float health,
        int hurtTime,
        boolean inGui,
        int hotbarSlot,
        boolean onGround,
        byte[] rgbTopDown,
        byte[] depthTopDownLittleEndian
    ) {
        MappedByteBuffer buf = this.shmBuffer;
        if (buf == null) {
            return -1;
        }
        long seq = ++this.seqCounter;
        int slotIdx = (int) (seq % SHM_SLOT_COUNT);
        int base = slotIdx * SLOT_STRIDE_BYTES;

        // Pack exact 64-byte SlotHeader matching contracts/ipc.py (<QQ8ffHBBB7x)
        ByteBuffer hdr = ByteBuffer.allocate(SLOT_HEADER_SIZE).order(ByteOrder.LITTLE_ENDIAN);
        hdr.putLong(seq);
        hdr.putLong(timestampNs);
        hdr.putFloat(x);
        hdr.putFloat(y);
        hdr.putFloat(z);
        hdr.putFloat(yawDeg);
        hdr.putFloat(pitchDeg);
        hdr.putFloat(fovDeg);
        hdr.putFloat(nearPlane);
        hdr.putFloat(farPlane);
        hdr.putFloat(health);
        hdr.putShort((short) Math.max(0, Math.min(65535, hurtTime)));
        hdr.put((byte) (inGui ? 1 : 0));
        hdr.put((byte) (hotbarSlot & 0xFF));
        hdr.put((byte) (onGround ? 1 : 0));
        while (hdr.hasRemaining()) {
            hdr.put((byte) 0);
        }

        buf.position(base);
        buf.put(hdr.array());
        buf.put(rgbTopDown, 0, Math.min(rgbTopDown.length, RGB_BYTES));
        buf.put(depthTopDownLittleEndian, 0, Math.min(depthTopDownLittleEndian.length, DEPTH_BYTES));

        sendSocketMessage(MSG_FRAME_READY, timestampNs, new byte[]{(byte) slotIdx});
        return slotIdx;
    }

    public void sendIncomingVoicePcm(long timestampNs, UUID speakerId, float azimuthDeg, byte[] pcm48Le) {
        ByteBuffer payload = ByteBuffer.allocate(20 + pcm48Le.length).order(ByteOrder.LITTLE_ENDIAN);
        payload.putLong(speakerId.getMostSignificantBits());
        payload.putLong(speakerId.getLeastSignificantBits());
        payload.putFloat(azimuthDeg);
        payload.put(pcm48Le);
        sendSocketMessage(MSG_SVC_RX_PCM, timestampNs, payload.array());
    }

    private void sendSocketMessage(byte msgType, long timestampNs, byte[] payload) {
        SocketChannel client = this.activeClient;
        if (client == null || !client.isOpen()) {
            return;
        }
        ByteBuffer frame = ByteBuffer.allocate(13 + payload.length).order(ByteOrder.LITTLE_ENDIAN);
        frame.put(msgType);
        frame.putInt(payload.length);
        frame.putLong(timestampNs);
        frame.put(payload);
        frame.flip();
        synchronized (sendLock) {
            try {
                while (frame.hasRemaining()) {
                    client.write(frame);
                }
            } catch (IOException ignored) {
                this.activeClient = null;
                try {
                    client.close();
                } catch (IOException closeIgnored) {
                }
            }
        }
    }
}
