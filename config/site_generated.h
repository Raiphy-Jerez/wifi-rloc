#pragma once
namespace cps {
constexpr unsigned SITE_FRAME=1;
constexpr unsigned CHANNELS[]={1,2,3,4,5,6,7,8,9,10,11};
constexpr unsigned SLOTS[]={3000,6000,9000,12000,15000,18000,21000,23000};
constexpr float ANCHORS[8][3]={{0.0f,0.0f,0.0f},{20.0f,0.0f,0.0f},{20.0f,20.0f,0.0f},{0.0f,20.0f,0.0f},{0.0f,0.0f,0.0f},{0.0f,0.0f,0.0f},{0.0f,0.0f,0.0f},{0.0f,0.0f,0.0f}};
constexpr unsigned ANCHOR_COUNT=4;
}
