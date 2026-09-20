<<<<<<< HEAD
/*
 * SPDX-FileCopyrightText: 2025-2026 Espressif Systems (Shanghai) CO LTD
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#include <stdio.h>
#include <string.h>
#include <stdlib.h>

#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "freertos/queue.h"

#include "nvs_flash.h"

#include "esp_mac.h"
#include "rom/ets_sys.h"
#include "esp_log.h"
#include "esp_wifi.h"
#include "esp_netif.h"
#include "esp_now.h"
#include "esp_csi_gain_ctrl.h"

#define CONFIG_LESS_INTERFERENCE_CHANNEL    13
#if CONFIG_IDF_TARGET_ESP32C5 || CONFIG_IDF_TARGET_ESP32C61 || (CONFIG_IDF_TARGET_ESP32C6 && ESP_IDF_VERSION >= ESP_IDF_VERSION_VAL(5, 4, 0))
#define CONFIG_WIFI_BAND_MODE               WIFI_BAND_MODE_2G_ONLY
#define CONFIG_WIFI_2G_BANDWIDTHS           WIFI_BW20
#define CONFIG_WIFI_5G_BANDWIDTHS           WIFI_BW_HT40
#define CONFIG_WIFI_2G_PROTOCOL             WIFI_PROTOCOL_11N
#define CONFIG_WIFI_5G_PROTOCOL             WIFI_PROTOCOL_11N
#else
#define CONFIG_WIFI_BANDWIDTH               WIFI_BW40
#endif

#define CONFIG_ESP_NOW_PHYMODE              WIFI_PHY_MODE_HT20
#define CONFIG_ESP_NOW_RATE                 WIFI_PHY_RATE_MCS0_LGI
#define CONFIG_FORCE_GAIN                   1

#if CONFIG_IDF_TARGET_ESP32C5 || CONFIG_IDF_TARGET_ESP32C61
#define CSI_FORCE_LLTF                      0
#endif

#if CONFIG_IDF_TARGET_ESP32S3 || CONFIG_IDF_TARGET_ESP32C3 || CONFIG_IDF_TARGET_ESP32C5 || CONFIG_IDF_TARGET_ESP32C6 || CONFIG_IDF_TARGET_ESP32C61
#define CONFIG_GAIN_CONTROL                 1
#endif

#if ESP_IDF_VERSION >= ESP_IDF_VERSION_VAL(6, 0, 0)
#define ESP_IF_WIFI_STA ESP_MAC_WIFI_STA
#endif

/* Maximum CSI buffer length for ESP32-C6 HT20 adalah 256 bytes */
#define CSI_BUF_MAX_LEN     256

/* Depth of the FreeRTOS queue — holds up to 512 unprinted packets before dropping */
#define CSI_QUEUE_DEPTH     512

static const uint8_t CONFIG_CSI_SEND_MAC[] = {0x1a, 0x00, 0x00, 0x00, 0x00, 0x03};
static const char *TAG = "csi_recv";

/* ── Struct copied inside the callback; printed by the logger task ─────── */
typedef struct {
    uint32_t rx_id;
    uint8_t  mac[6];
    int8_t   rssi;
    uint8_t  rate;
    int8_t   noise_floor;
    int8_t   fft_gain;
    uint8_t  agc_gain;
    uint8_t  channel;
    uint32_t timestamp;
    uint16_t sig_len;
    uint8_t  rx_format;        /* cur_bb_format */
    uint16_t buf_len;          /* actual number of bytes in buf[] */
    int8_t   buf[CSI_BUF_MAX_LEN];
    float    compensate_gain;
    bool     first_word_invalid;
} csi_packet_t;

/* ── Global FreeRTOS queue ──────────────────────────────────────────────── */
static QueueHandle_t s_csi_queue = NULL;

/* ── Header printed once at startup ────────────────────────────────────── */
static bool s_header_printed = false;

/* ═══════════════════════════════════════════════════════════════════════════
 * UART LOGGER TASK (High-Performance String Builder)
 * ═══════════════════════════════════════════════════════════════════════════ */
static void uart_logger_task(void *arg)
{
    csi_packet_t pkt;
    static char out_str[4096]; // Diperbesar jadi 4K agar sangat aman dari overflow
    int len;

    /* Print CSV header once */
    printf("type,seq,mac,rssi,rate,noise_floor,fft_gain,agc_gain,"
           "channel,local_timestamp,sig_len,rx_format,len,first_word,data\n");
    fflush(stdout);

    while (1) {
        /* Block indefinitely until a packet arrives in the queue */
        if (xQueueReceive(s_csi_queue, &pkt, portMAX_DELAY) != pdTRUE) {
            continue;
        }

        len = 0;
        
        /* ── 1. Rangkai Metadata ── */
        len += snprintf(out_str + len, sizeof(out_str) - len,
                "CSI_DATA,%lu," MACSTR ",%d,%d,%d,%d,%d,%d,%lu,%d,%d",
                (unsigned long)pkt.rx_id,
                MAC2STR(pkt.mac),
                pkt.rssi, pkt.rate, pkt.noise_floor, pkt.fft_gain, pkt.agc_gain,
                pkt.channel, (unsigned long)pkt.timestamp, pkt.sig_len, pkt.rx_format);

        /* ── 2. Rangkai CSI data array ── */
#if (CONFIG_IDF_TARGET_ESP32C5 || CONFIG_IDF_TARGET_ESP32C61) && CSI_FORCE_LLTF
        int n_pairs = (pkt.buf_len - 2) / 2;
        len += snprintf(out_str + len, sizeof(out_str) - len, ",%d,%d,\"[", n_pairs, (int)pkt.first_word_invalid);
        for (int i = 0; i < pkt.buf_len - 2; i += 2) {
            int16_t val = ((int16_t)(((((uint16_t)(uint8_t)pkt.buf[i + 1]) << 8) | (uint8_t)pkt.buf[i]) << 4) >> 4);
            val = (int16_t)(pkt.compensate_gain * val);
            len += snprintf(out_str + len, sizeof(out_str) - len, i == 0 ? "%d" : ",%d", val);
        }
#else
        len += snprintf(out_str + len, sizeof(out_str) - len, ",%d,%d,\"[", pkt.buf_len, (int)pkt.first_word_invalid);
        for (int i = 0; i < pkt.buf_len; i++) {
            int16_t val = (int16_t)(pkt.compensate_gain * pkt.buf[i]);
            len += snprintf(out_str + len, sizeof(out_str) - len, i == 0 ? "%d" : ",%d", val);
        }
#endif
        len += snprintf(out_str + len, sizeof(out_str) - len, "]\"\n");

        /* ── 3. Print dan Paksa Flush (SANGAT KRUSIAL UNTUK NATIVE USB) ── */
        printf("%s", out_str);
        fflush(stdout);
    }
}

/* ═══════════════════════════════════════════════════════════════════════════
 * CSI RX CALLBACK  — zero printing, minimum work
 * ═══════════════════════════════════════════════════════════════════════════ */
static void wifi_csi_rx_cb(void *ctx, wifi_csi_info_t *info)
{
    if (!info || !info->buf) {
        return;
    }
    if (memcmp(info->mac, CONFIG_CSI_SEND_MAC, 6)) {
        return;
    }

    const wifi_pkt_rx_ctrl_t *rx_ctrl = &info->rx_ctrl;
    static int s_count = 0;
    float compensate_gain = 1.0f;
    static uint8_t agc_gain = 0;
    static int8_t  fft_gain = 0;

#if CONFIG_GAIN_CONTROL
    static uint8_t agc_gain_baseline = 0;
    static int8_t  fft_gain_baseline = 0;
    esp_csi_gain_ctrl_get_rx_gain(rx_ctrl, &agc_gain, &fft_gain);
    if (s_count < 100) {
        esp_csi_gain_ctrl_record_rx_gain(agc_gain, fft_gain);
    } else if (s_count == 100) {
        esp_csi_gain_ctrl_get_rx_gain_baseline(&agc_gain_baseline, &fft_gain_baseline);
#if CONFIG_FORCE_GAIN
        esp_csi_gain_ctrl_set_rx_force_gain(agc_gain_baseline, fft_gain_baseline);
#endif
    }
    esp_csi_gain_ctrl_get_gain_compensation(&compensate_gain, agc_gain, fft_gain);
#endif

    /* ── Build packet struct on the stack ── */
    csi_packet_t pkt = {0};

    pkt.rx_id           = *(uint32_t *)(info->payload + 15);
    memcpy(pkt.mac, info->mac, 6);
    pkt.rssi            = (int8_t)rx_ctrl->rssi;
    pkt.rate            = (uint8_t)rx_ctrl->rate;
    pkt.noise_floor     = (int8_t)rx_ctrl->noise_floor;
    pkt.fft_gain        = fft_gain;
    pkt.agc_gain        = agc_gain;
    pkt.channel         = (uint8_t)rx_ctrl->channel;
    pkt.timestamp       = rx_ctrl->timestamp;
    pkt.sig_len         = (uint16_t)rx_ctrl->sig_len;
    pkt.rx_format       = (uint8_t)rx_ctrl->cur_bb_format;
    pkt.compensate_gain = compensate_gain;
    pkt.first_word_invalid = (bool)info->first_word_invalid;

    /* Copy CSI buffer — clamp to our fixed-size array */
    uint16_t copy_len = (info->len < CSI_BUF_MAX_LEN) ? info->len : CSI_BUF_MAX_LEN;
    memcpy(pkt.buf, info->buf, copy_len);
    pkt.buf_len = copy_len;

    /* Push to queue; drop silently if full (0 tick timeout = never block) */
    if (xQueueSend(s_csi_queue, &pkt, 0) != pdTRUE) {
        /* Queue full — packet dropped. Uncomment to monitor: */
        // s_dropped_count++;
    }

    s_count++;
}

/* ═══════════════════════════════════════════════════════════════════════════
 * Wi-Fi / ESP-NOW / CSI init  (unchanged from original)
 * ═══════════════════════════════════════════════════════════════════════════ */
static void wifi_init(void)
{
    ESP_ERROR_CHECK(esp_event_loop_create_default());
    ESP_ERROR_CHECK(esp_netif_init());
    wifi_init_config_t cfg = WIFI_INIT_CONFIG_DEFAULT();
    ESP_ERROR_CHECK(esp_wifi_init(&cfg));
    ESP_ERROR_CHECK(esp_wifi_set_mode(WIFI_MODE_STA));
    ESP_ERROR_CHECK(esp_wifi_set_storage(WIFI_STORAGE_RAM));

#if CONFIG_IDF_TARGET_ESP32C5
    ESP_ERROR_CHECK(esp_wifi_start());
    esp_wifi_set_band_mode(CONFIG_WIFI_BAND_MODE);
    wifi_protocols_t protocols = {
        .ghz_2g = CONFIG_WIFI_2G_PROTOCOL,
        .ghz_5g = CONFIG_WIFI_5G_PROTOCOL
    };
    ESP_ERROR_CHECK(esp_wifi_set_protocols(ESP_IF_WIFI_STA, &protocols));
    wifi_bandwidths_t bandwidth = {
        .ghz_2g = CONFIG_WIFI_2G_BANDWIDTHS,
        .ghz_5g = CONFIG_WIFI_5G_BANDWIDTHS
    };
    ESP_ERROR_CHECK(esp_wifi_set_bandwidths(ESP_IF_WIFI_STA, &bandwidth));
#elif (CONFIG_IDF_TARGET_ESP32C6 && ESP_IDF_VERSION >= ESP_IDF_VERSION_VAL(5, 4, 0)) || CONFIG_IDF_TARGET_ESP32C61
    ESP_ERROR_CHECK(esp_wifi_start());
    esp_wifi_set_band_mode(CONFIG_WIFI_BAND_MODE);
    wifi_protocols_t protocols = {
        .ghz_2g = CONFIG_WIFI_2G_PROTOCOL,
    };
    ESP_ERROR_CHECK(esp_wifi_set_protocols(ESP_IF_WIFI_STA, &protocols));
    wifi_bandwidths_t bandwidth = {
        .ghz_2g = CONFIG_WIFI_2G_BANDWIDTHS,
    };
    ESP_ERROR_CHECK(esp_wifi_set_bandwidths(ESP_IF_WIFI_STA, &bandwidth));
#else
    ESP_ERROR_CHECK(esp_wifi_set_bandwidth(ESP_IF_WIFI_STA, CONFIG_WIFI_BANDWIDTH));
    ESP_ERROR_CHECK(esp_wifi_start());
#endif

    ESP_ERROR_CHECK(esp_wifi_set_ps(WIFI_PS_NONE));
    ESP_ERROR_CHECK(esp_wifi_set_max_tx_power(80)); // Added by Antigravity for MAX Signal Strength

#if CONFIG_IDF_TARGET_ESP32C5
    if ((CONFIG_WIFI_BAND_MODE == WIFI_BAND_MODE_2G_ONLY && CONFIG_WIFI_2G_BANDWIDTHS == WIFI_BW_HT20)
            || (CONFIG_WIFI_BAND_MODE == WIFI_BAND_MODE_5G_ONLY && CONFIG_WIFI_5G_BANDWIDTHS == WIFI_BW_HT20)) {
        ESP_ERROR_CHECK(esp_wifi_set_channel(CONFIG_LESS_INTERFERENCE_CHANNEL, WIFI_SECOND_CHAN_NONE));
    } else {
        ESP_ERROR_CHECK(esp_wifi_set_channel(CONFIG_LESS_INTERFERENCE_CHANNEL, WIFI_SECOND_CHAN_BELOW));
    }
#elif (CONFIG_IDF_TARGET_ESP32C6 && ESP_IDF_VERSION >= ESP_IDF_VERSION_VAL(5, 4, 0)) || CONFIG_IDF_TARGET_ESP32C61
    if (CONFIG_WIFI_BAND_MODE == WIFI_BAND_MODE_2G_ONLY && CONFIG_WIFI_2G_BANDWIDTHS == WIFI_BW20) {
        ESP_ERROR_CHECK(esp_wifi_set_channel(CONFIG_LESS_INTERFERENCE_CHANNEL, WIFI_SECOND_CHAN_NONE));
    } else {
        ESP_ERROR_CHECK(esp_wifi_set_channel(CONFIG_LESS_INTERFERENCE_CHANNEL, WIFI_SECOND_CHAN_BELOW));
    }
#else
    if (CONFIG_WIFI_BANDWIDTH == WIFI_BW20) {
        ESP_ERROR_CHECK(esp_wifi_set_channel(CONFIG_LESS_INTERFERENCE_CHANNEL, WIFI_SECOND_CHAN_NONE));
    } else {
        ESP_ERROR_CHECK(esp_wifi_set_channel(CONFIG_LESS_INTERFERENCE_CHANNEL, WIFI_SECOND_CHAN_BELOW));
    }
#endif

    ESP_ERROR_CHECK(esp_wifi_set_mac(WIFI_IF_STA, CONFIG_CSI_SEND_MAC));
}

static void wifi_esp_now_init(esp_now_peer_info_t peer)
{
    ESP_ERROR_CHECK(esp_now_init());
    ESP_ERROR_CHECK(esp_now_set_pmk((uint8_t *)"pmk1234567890123"));
    esp_now_rate_config_t rate_config = {
        .phymode = CONFIG_ESP_NOW_PHYMODE,
        .rate    = CONFIG_ESP_NOW_RATE,
        .ersu    = false,
        .dcm     = false
    };
    ESP_ERROR_CHECK(esp_now_add_peer(&peer));
    ESP_ERROR_CHECK(esp_now_set_peer_rate_config(peer.peer_addr, &rate_config));
}

static void wifi_csi_init(void)
{
    ESP_ERROR_CHECK(esp_wifi_set_promiscuous(true));

#if CONFIG_IDF_TARGET_ESP32C5 || CONFIG_IDF_TARGET_ESP32C61
    wifi_csi_config_t csi_config = {
        .enable                   = true,
        .acquire_csi_legacy       = false,
        .acquire_csi_force_lltf   = CSI_FORCE_LLTF,
        .acquire_csi_ht20         = true,
        .acquire_csi_ht40         = true,
        .acquire_csi_vht          = false,
        .acquire_csi_su           = false,
        .acquire_csi_mu           = false,
        .acquire_csi_dcm          = false,
        .acquire_csi_beamformed   = false,
        .acquire_csi_he_stbc_mode = 2,
        .val_scale_cfg            = 0,
        .dump_ack_en              = false,
        .reserved                 = false
    };
#elif CONFIG_IDF_TARGET_ESP32C6
    wifi_csi_config_t csi_config = {
        .enable                 = true,
        .acquire_csi_legacy     = false,
        .acquire_csi_ht20       = true,
        .acquire_csi_ht40       = false,
        .acquire_csi_su         = true,
        .acquire_csi_mu         = true,
        .acquire_csi_dcm        = true,
        .acquire_csi_beamformed = true,
        .acquire_csi_he_stbc    = 2,
        .val_scale_cfg          = false,
        .dump_ack_en            = false,
        .reserved               = false
    };
#else
    wifi_csi_config_t csi_config = {
        .lltf_en           = true,
        .htltf_en          = true,
        .stbc_htltf2_en    = true,
        .ltf_merge_en      = true,
        .channel_filter_en = true,
        .manu_scale        = false,
        .shift             = false,
    };
#endif
    ESP_ERROR_CHECK(esp_wifi_set_csi_config(&csi_config));
    ESP_ERROR_CHECK(esp_wifi_set_csi_rx_cb(wifi_csi_rx_cb, NULL));
    ESP_ERROR_CHECK(esp_wifi_set_csi(true));
}

/* ═══════════════════════════════════════════════════════════════════════════
 * APP MAIN
 * ═══════════════════════════════════════════════════════════════════════════ */
void app_main(void)
{
    /* NVS */
    esp_err_t ret = nvs_flash_init();
    if (ret == ESP_ERR_NVS_NO_FREE_PAGES || ret == ESP_ERR_NVS_NEW_VERSION_FOUND) {
        ESP_ERROR_CHECK(nvs_flash_erase());
        ret = nvs_flash_init();
    }
    ESP_ERROR_CHECK(ret);

    /* Create the FreeRTOS queue BEFORE starting Wi-Fi so the callback
       never races with a NULL queue handle */
    s_csi_queue = xQueueCreate(CSI_QUEUE_DEPTH, sizeof(csi_packet_t));
    configASSERT(s_csi_queue != NULL);

    /* Spawn the UART logger task
       - Stack 8192: Cukup untuk out_str[4096] + overhead printf/snprintf */
    xTaskCreate(uart_logger_task, "csi_logger", 4096, NULL, 5, NULL);

    /* Wi-Fi → ESP-NOW → CSI */
    wifi_init();

    esp_now_peer_info_t peer = {
        .channel   = CONFIG_LESS_INTERFERENCE_CHANNEL,
        .ifidx     = WIFI_IF_STA,
        .encrypt   = false,
        .peer_addr = {0xff, 0xff, 0xff, 0xff, 0xff, 0xff},
    };
    wifi_esp_now_init(peer);
    wifi_csi_init();
=======
/*
 * SPDX-FileCopyrightText: 2025-2026 Espressif Systems (Shanghai) CO LTD
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#include <stdio.h>
#include <string.h>
#include <stdlib.h>

#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "freertos/queue.h"

#include "nvs_flash.h"

#include "esp_mac.h"
#include "rom/ets_sys.h"
#include "esp_log.h"
#include "esp_wifi.h"
#include "esp_netif.h"
#include "esp_now.h"
#include "esp_csi_gain_ctrl.h"

#define CONFIG_LESS_INTERFERENCE_CHANNEL    13
#if CONFIG_IDF_TARGET_ESP32C5 || CONFIG_IDF_TARGET_ESP32C61 || (CONFIG_IDF_TARGET_ESP32C6 && ESP_IDF_VERSION >= ESP_IDF_VERSION_VAL(5, 4, 0))
#define CONFIG_WIFI_BAND_MODE               WIFI_BAND_MODE_2G_ONLY
#define CONFIG_WIFI_2G_BANDWIDTHS           WIFI_BW20
#define CONFIG_WIFI_5G_BANDWIDTHS           WIFI_BW_HT40
#define CONFIG_WIFI_2G_PROTOCOL             WIFI_PROTOCOL_11N
#define CONFIG_WIFI_5G_PROTOCOL             WIFI_PROTOCOL_11N
#else
#define CONFIG_WIFI_BANDWIDTH               WIFI_BW40
#endif

#define CONFIG_ESP_NOW_PHYMODE              WIFI_PHY_MODE_HT20
#define CONFIG_ESP_NOW_RATE                 WIFI_PHY_RATE_MCS0_LGI
#define CONFIG_FORCE_GAIN                   1

#if CONFIG_IDF_TARGET_ESP32C5 || CONFIG_IDF_TARGET_ESP32C61
#define CSI_FORCE_LLTF                      0
#endif

#if CONFIG_IDF_TARGET_ESP32S3 || CONFIG_IDF_TARGET_ESP32C3 || CONFIG_IDF_TARGET_ESP32C5 || CONFIG_IDF_TARGET_ESP32C6 || CONFIG_IDF_TARGET_ESP32C61
#define CONFIG_GAIN_CONTROL                 1
#endif

#if ESP_IDF_VERSION >= ESP_IDF_VERSION_VAL(6, 0, 0)
#define ESP_IF_WIFI_STA ESP_MAC_WIFI_STA
#endif

/* Maximum CSI buffer length for ESP32-C6 HT20 adalah 256 bytes */
#define CSI_BUF_MAX_LEN     256

/* Depth of the FreeRTOS queue — holds up to 512 unprinted packets before dropping */
#define CSI_QUEUE_DEPTH     512

static const uint8_t CONFIG_CSI_SEND_MAC[] = {0x1a, 0x00, 0x00, 0x00, 0x00, 0x03};
static const char *TAG = "csi_recv";

/* ── Struct copied inside the callback; printed by the logger task ─────── */
typedef struct {
    uint32_t rx_id;
    uint8_t  mac[6];
    int8_t   rssi;
    uint8_t  rate;
    int8_t   noise_floor;
    int8_t   fft_gain;
    uint8_t  agc_gain;
    uint8_t  channel;
    uint32_t timestamp;
    uint16_t sig_len;
    uint8_t  rx_format;        /* cur_bb_format */
    uint16_t buf_len;          /* actual number of bytes in buf[] */
    int8_t   buf[CSI_BUF_MAX_LEN];
    float    compensate_gain;
    bool     first_word_invalid;
} csi_packet_t;

/* ── Global FreeRTOS queue ──────────────────────────────────────────────── */
static QueueHandle_t s_csi_queue = NULL;

static volatile uint32_t s_csi_callback_count = 0;
static volatile uint32_t s_queue_drop_count   = 0;
static volatile uint32_t s_logger_count       = 0;

/* ── Header printed once at startup ────────────────────────────────────── */
static bool s_header_printed = false;

/* ═══════════════════════════════════════════════════════════════════════════
 * UART LOGGER TASK (High-Performance String Builder)
 * ═══════════════════════════════════════════════════════════════════════════ */
static void uart_logger_task(void *arg)
{
    csi_packet_t pkt;
    static char out_str[4096]; // Diperbesar jadi 4K agar sangat aman dari overflow
    int len;

    /* Print CSV header once */
    printf("type,seq,mac,rssi,rate,noise_floor,fft_gain,agc_gain,"
           "channel,local_timestamp,sig_len,rx_format,len,first_word,data\n");
    fflush(stdout);

    while (1) {
        /* Block indefinitely until a packet arrives in the queue */
        if (xQueueReceive(s_csi_queue, &pkt, portMAX_DELAY) != pdTRUE) {
            continue;
        }

        s_logger_count++;

        len = 0;
        
        /* ── 1. Rangkai Metadata ── */
        len += snprintf(out_str + len, sizeof(out_str) - len,
                "CSI_DATA,%lu," MACSTR ",%d,%d,%d,%d,%d,%d,%lu,%d,%d",
                (unsigned long)pkt.rx_id,
                MAC2STR(pkt.mac),
                pkt.rssi, pkt.rate, pkt.noise_floor, pkt.fft_gain, pkt.agc_gain,
                pkt.channel, (unsigned long)pkt.timestamp, pkt.sig_len, pkt.rx_format);

        /* ── 2. Rangkai CSI data array ── */
#if (CONFIG_IDF_TARGET_ESP32C5 || CONFIG_IDF_TARGET_ESP32C61) && CSI_FORCE_LLTF
        int n_pairs = (pkt.buf_len - 2) / 2;
        len += snprintf(out_str + len, sizeof(out_str) - len, ",%d,%d,\"[", n_pairs, (int)pkt.first_word_invalid);
        for (int i = 0; i < pkt.buf_len - 2; i += 2) {
            int16_t val = ((int16_t)(((((uint16_t)(uint8_t)pkt.buf[i + 1]) << 8) | (uint8_t)pkt.buf[i]) << 4) >> 4);
            val = (int16_t)(pkt.compensate_gain * val);
            len += snprintf(out_str + len, sizeof(out_str) - len, i == 0 ? "%d" : ",%d", val);
        }
#else
        len += snprintf(out_str + len, sizeof(out_str) - len, ",%d,%d,\"[", pkt.buf_len, (int)pkt.first_word_invalid);
        for (int i = 0; i < pkt.buf_len; i++) {
            int16_t val = (int16_t)(pkt.compensate_gain * pkt.buf[i]);
            len += snprintf(out_str + len, sizeof(out_str) - len, i == 0 ? "%d" : ",%d", val);
        }
#endif
        len += snprintf(out_str + len, sizeof(out_str) - len, "]\"\n");

        /* ── 3. Print dan Paksa Flush (SANGAT KRUSIAL UNTUK NATIVE USB) ── */
        printf("%s", out_str);
        fflush(stdout);
    }
}

/* ═══════════════════════════════════════════════════════════════════════════
 * CSI RX CALLBACK  — zero printing, minimum work
 * ═══════════════════════════════════════════════════════════════════════════ */
static void wifi_csi_rx_cb(void *ctx, wifi_csi_info_t *info)
{
    if (!info || !info->buf) {
        return;
    }
    if (memcmp(info->mac, CONFIG_CSI_SEND_MAC, 6)) {
        return;
    }

    s_csi_callback_count++; 

    const wifi_pkt_rx_ctrl_t *rx_ctrl = &info->rx_ctrl;
    static int s_count = 0;
    float compensate_gain = 1.0f;
    static uint8_t agc_gain = 0;
    static int8_t  fft_gain = 0;

#if CONFIG_GAIN_CONTROL
    static uint8_t agc_gain_baseline = 0;
    static int8_t  fft_gain_baseline = 0;
    esp_csi_gain_ctrl_get_rx_gain(rx_ctrl, &agc_gain, &fft_gain);
    if (s_count < 100) {
        esp_csi_gain_ctrl_record_rx_gain(agc_gain, fft_gain);
    } else if (s_count == 100) {
        esp_csi_gain_ctrl_get_rx_gain_baseline(&agc_gain_baseline, &fft_gain_baseline);
#if CONFIG_FORCE_GAIN
        esp_csi_gain_ctrl_set_rx_force_gain(agc_gain_baseline, fft_gain_baseline);
#endif
    }
    esp_csi_gain_ctrl_get_gain_compensation(&compensate_gain, agc_gain, fft_gain);
#endif

    /* ── Build packet struct on the stack ── */
    csi_packet_t pkt = {0};

    pkt.rx_id           = *(uint32_t *)(info->payload + 15);
    memcpy(pkt.mac, info->mac, 6);
    pkt.rssi            = (int8_t)rx_ctrl->rssi;
    pkt.rate            = (uint8_t)rx_ctrl->rate;
    pkt.noise_floor     = (int8_t)rx_ctrl->noise_floor;
    pkt.fft_gain        = fft_gain;
    pkt.agc_gain        = agc_gain;
    pkt.channel         = (uint8_t)rx_ctrl->channel;
    pkt.timestamp       = rx_ctrl->timestamp;
    pkt.sig_len         = (uint16_t)rx_ctrl->sig_len;
    pkt.rx_format       = (uint8_t)rx_ctrl->cur_bb_format;
    pkt.compensate_gain = compensate_gain;
    pkt.first_word_invalid = (bool)info->first_word_invalid;

    /* Copy CSI buffer — clamp to our fixed-size array */
    uint16_t copy_len = (info->len < CSI_BUF_MAX_LEN) ? info->len : CSI_BUF_MAX_LEN;
    memcpy(pkt.buf, info->buf, copy_len);
    pkt.buf_len = copy_len;

    /* Push to queue; drop silently if full (0 tick timeout = never block) */
    if (xQueueSend(s_csi_queue, &pkt, 0) != pdTRUE) {
        s_queue_drop_count++;
    }

    s_count++;
}

/* ═══════════════════════════════════════════════════════════════════════════
 * Wi-Fi / ESP-NOW / CSI init  (unchanged from original)
 * ═══════════════════════════════════════════════════════════════════════════ */
static void wifi_init(void)
{
    ESP_ERROR_CHECK(esp_event_loop_create_default());
    ESP_ERROR_CHECK(esp_netif_init());
    wifi_init_config_t cfg = WIFI_INIT_CONFIG_DEFAULT();
    ESP_ERROR_CHECK(esp_wifi_init(&cfg));
    ESP_ERROR_CHECK(esp_wifi_set_mode(WIFI_MODE_STA));
    ESP_ERROR_CHECK(esp_wifi_set_storage(WIFI_STORAGE_RAM));

#if CONFIG_IDF_TARGET_ESP32C5
    ESP_ERROR_CHECK(esp_wifi_start());
    esp_wifi_set_band_mode(CONFIG_WIFI_BAND_MODE);
    wifi_protocols_t protocols = {
        .ghz_2g = CONFIG_WIFI_2G_PROTOCOL,
        .ghz_5g = CONFIG_WIFI_5G_PROTOCOL
    };
    ESP_ERROR_CHECK(esp_wifi_set_protocols(ESP_IF_WIFI_STA, &protocols));
    wifi_bandwidths_t bandwidth = {
        .ghz_2g = CONFIG_WIFI_2G_BANDWIDTHS,
        .ghz_5g = CONFIG_WIFI_5G_BANDWIDTHS
    };
    ESP_ERROR_CHECK(esp_wifi_set_bandwidths(ESP_IF_WIFI_STA, &bandwidth));
#elif (CONFIG_IDF_TARGET_ESP32C6 && ESP_IDF_VERSION >= ESP_IDF_VERSION_VAL(5, 4, 0)) || CONFIG_IDF_TARGET_ESP32C61
    ESP_ERROR_CHECK(esp_wifi_start());
    esp_wifi_set_band_mode(CONFIG_WIFI_BAND_MODE);
    wifi_protocols_t protocols = {
        .ghz_2g = CONFIG_WIFI_2G_PROTOCOL,
    };
    ESP_ERROR_CHECK(esp_wifi_set_protocols(ESP_IF_WIFI_STA, &protocols));
    wifi_bandwidths_t bandwidth = {
        .ghz_2g = CONFIG_WIFI_2G_BANDWIDTHS,
    };
    ESP_ERROR_CHECK(esp_wifi_set_bandwidths(ESP_IF_WIFI_STA, &bandwidth));
#else
    ESP_ERROR_CHECK(esp_wifi_set_bandwidth(ESP_IF_WIFI_STA, CONFIG_WIFI_BANDWIDTH));
    ESP_ERROR_CHECK(esp_wifi_start());
#endif

    ESP_ERROR_CHECK(esp_wifi_set_ps(WIFI_PS_NONE));

#if CONFIG_IDF_TARGET_ESP32C5
    if ((CONFIG_WIFI_BAND_MODE == WIFI_BAND_MODE_2G_ONLY && CONFIG_WIFI_2G_BANDWIDTHS == WIFI_BW_HT20)
            || (CONFIG_WIFI_BAND_MODE == WIFI_BAND_MODE_5G_ONLY && CONFIG_WIFI_5G_BANDWIDTHS == WIFI_BW_HT20)) {
        ESP_ERROR_CHECK(esp_wifi_set_channel(CONFIG_LESS_INTERFERENCE_CHANNEL, WIFI_SECOND_CHAN_NONE));
    } else {
        ESP_ERROR_CHECK(esp_wifi_set_channel(CONFIG_LESS_INTERFERENCE_CHANNEL, WIFI_SECOND_CHAN_BELOW));
    }
#elif (CONFIG_IDF_TARGET_ESP32C6 && ESP_IDF_VERSION >= ESP_IDF_VERSION_VAL(5, 4, 0)) || CONFIG_IDF_TARGET_ESP32C61
    if (CONFIG_WIFI_BAND_MODE == WIFI_BAND_MODE_2G_ONLY && CONFIG_WIFI_2G_BANDWIDTHS == WIFI_BW20) {
        ESP_ERROR_CHECK(esp_wifi_set_channel(CONFIG_LESS_INTERFERENCE_CHANNEL, WIFI_SECOND_CHAN_NONE));
    } else {
        ESP_ERROR_CHECK(esp_wifi_set_channel(CONFIG_LESS_INTERFERENCE_CHANNEL, WIFI_SECOND_CHAN_BELOW));
    }
#else
    if (CONFIG_WIFI_BANDWIDTH == WIFI_BW20) {
        ESP_ERROR_CHECK(esp_wifi_set_channel(CONFIG_LESS_INTERFERENCE_CHANNEL, WIFI_SECOND_CHAN_NONE));
    } else {
        ESP_ERROR_CHECK(esp_wifi_set_channel(CONFIG_LESS_INTERFERENCE_CHANNEL, WIFI_SECOND_CHAN_BELOW));
    }
#endif

    ESP_ERROR_CHECK(esp_wifi_set_mac(WIFI_IF_STA, CONFIG_CSI_SEND_MAC));
}

static void wifi_esp_now_init(esp_now_peer_info_t peer)
{
    ESP_ERROR_CHECK(esp_now_init());
    ESP_ERROR_CHECK(esp_now_set_pmk((uint8_t *)"pmk1234567890123"));
    esp_now_rate_config_t rate_config = {
        .phymode = CONFIG_ESP_NOW_PHYMODE,
        .rate    = CONFIG_ESP_NOW_RATE,
        .ersu    = false,
        .dcm     = false
    };
    ESP_ERROR_CHECK(esp_now_add_peer(&peer));
    ESP_ERROR_CHECK(esp_now_set_peer_rate_config(peer.peer_addr, &rate_config));
}

static void wifi_csi_init(void)
{
    ESP_ERROR_CHECK(esp_wifi_set_promiscuous(true));

#if CONFIG_IDF_TARGET_ESP32C5 || CONFIG_IDF_TARGET_ESP32C61
    wifi_csi_config_t csi_config = {
        .enable                   = true,
        .acquire_csi_legacy       = false,
        .acquire_csi_force_lltf   = CSI_FORCE_LLTF,
        .acquire_csi_ht20         = true,
        .acquire_csi_ht40         = true,
        .acquire_csi_vht          = false,
        .acquire_csi_su           = false,
        .acquire_csi_mu           = false,
        .acquire_csi_dcm          = false,
        .acquire_csi_beamformed   = false,
        .acquire_csi_he_stbc_mode = 2,
        .val_scale_cfg            = 0,
        .dump_ack_en              = false,
        .reserved                 = false
    };
#elif CONFIG_IDF_TARGET_ESP32C6
    wifi_csi_config_t csi_config = {
        .enable                 = true,
        .acquire_csi_legacy     = false,
        .acquire_csi_ht20       = true,
        .acquire_csi_ht40       = false,
        .acquire_csi_su         = true,
        .acquire_csi_mu         = true,
        .acquire_csi_dcm        = true,
        .acquire_csi_beamformed = true,
        .acquire_csi_he_stbc    = 2,
        .val_scale_cfg          = false,
        .dump_ack_en            = false,
        .reserved               = false
    };
#else
    wifi_csi_config_t csi_config = {
        .lltf_en           = true,
        .htltf_en          = true,
        .stbc_htltf2_en    = true,
        .ltf_merge_en      = true,
        .channel_filter_en = true,
        .manu_scale        = false,
        .shift             = false,
    };
#endif
    ESP_ERROR_CHECK(esp_wifi_set_csi_config(&csi_config));
    ESP_ERROR_CHECK(esp_wifi_set_csi_rx_cb(wifi_csi_rx_cb, NULL));
    ESP_ERROR_CHECK(esp_wifi_set_csi(true));
}

static void diagnostics_task(void *arg)
{
    uint32_t last_cb     = 0;
    uint32_t last_logged = 0;
    uint32_t last_drop   = 0;

    while (1) {
        vTaskDelay(pdMS_TO_TICKS(5000));

        uint32_t cb     = s_csi_callback_count;
        uint32_t logged = s_logger_count;
        uint32_t drop   = s_queue_drop_count;

        printf("CSI_STATS,callback_rate=%.1f,logger_rate=%.1f,"
               "queue_drop=%lu,queue_depth=%u\n",
               (cb - last_cb) / 5.0f,
               (logged - last_logged) / 5.0f,
               (unsigned long)(drop - last_drop),
               (unsigned)uxQueueMessagesWaiting(s_csi_queue));

        fflush(stdout);

        last_cb     = cb;
        last_logged = logged;
        last_drop   = drop;
    }
}

/* ═══════════════════════════════════════════════════════════════════════════
 * APP MAIN
 * ═══════════════════════════════════════════════════════════════════════════ */
void app_main(void)
{
    /* NVS */
    esp_err_t ret = nvs_flash_init();
    if (ret == ESP_ERR_NVS_NO_FREE_PAGES || ret == ESP_ERR_NVS_NEW_VERSION_FOUND) {
        ESP_ERROR_CHECK(nvs_flash_erase());
        ret = nvs_flash_init();
    }
    ESP_ERROR_CHECK(ret);

    /* Create the FreeRTOS queue BEFORE starting Wi-Fi so the callback
       never races with a NULL queue handle */
    s_csi_queue = xQueueCreate(CSI_QUEUE_DEPTH, sizeof(csi_packet_t));
    configASSERT(s_csi_queue != NULL);

    /* Spawn the UART logger task
       - Stack 8192: Cukup untuk out_str[4096] + overhead printf/snprintf */
    xTaskCreate(uart_logger_task, "csi_logger", 4096, NULL, 5, NULL);

    xTaskCreate(diagnostics_task, "csi_diag", 2048, NULL, 3, NULL);

    /* Wi-Fi → ESP-NOW → CSI */
    wifi_init();

    esp_now_peer_info_t peer = {
        .channel   = CONFIG_LESS_INTERFERENCE_CHANNEL,
        .ifidx     = WIFI_IF_STA,
        .encrypt   = false,
        .peer_addr = {0xff, 0xff, 0xff, 0xff, 0xff, 0xff},
    };
    wifi_esp_now_init(peer);
    wifi_csi_init();
>>>>>>> 43ab6ef3cdac2a69b3758d7387b02e1e053009de
}