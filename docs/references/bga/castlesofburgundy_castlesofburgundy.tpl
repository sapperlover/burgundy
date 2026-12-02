{OVERALL_GAME_HEADER}

<div id="finalScoring" class="whiteblock">
  <h2>{FINAL_SCORING}</h2>
  <table id="finalScoringTable" class="tableWindow">
  </table>
</div>

<div id="availableBoards" class="whiteblock">
  <div id="avBoard_ctnr_1" class="avBoard_ctnr">
    <div id="avBoardButton_1" class="bgabutton bgabutton_blue"></div>
    <div id="avBoard_1" class="avBoard"></div>
  </div>
  <div id="avBoard_ctnr_2" class="avBoard_ctnr">
    <div id="avBoardButton_2" class="bgabutton bgabutton_blue"></div>
    <div id="avBoard_2" class="avBoard"></div>
  </div>
</div>

<div id="main_board">
    <div id="whiteDie" class="cob_die"></div>
    <div id="phase_ctnr">
      <div id="phaseA" class="cob_phase"></div>
      <div id="phaseB" class="cob_phase"></div>
      <div id="phaseC" class="cob_phase"></div>
      <div id="phaseD" class="cob_phase"></div>
      <div id="phaseE" class="cob_phase"></div>
    </div>
    <div id="goods_round_ctnr">
      <!-- BEGIN goodsRound -->
          <div id="goods_round_{ROUND}" class="goods_round"></div>
      <!-- END goodsRound -->
    </div>

    <div id="ordertrack">
        <!-- BEGIN orderTrackSpot -->
            <div id="ordertrack_{NB}" class="ordertrack_spot"></div>
        <!-- END orderTrackSpot -->
    </div>
    <div id="ship_order_ctnr">
      <!-- BEGIN plShipOrder -->
          <div id="pl_ship_order_{PLAYER_ID}" class="pl_ship_order">
              <div id="move_up_button_{PLAYER_ID}" class="move_up_button icon_40"></div>
              <div class="plName_ship_order_ctnr" style="color: #{PLAYER_COLOR};">
                  <div id="turn_played_{PLAYER_ID}" class="cob_turn_played icon_40"></div>
                  <span class="plName_ship_order" style="color: #{PLAYER_COLOR};">{PLAYER_NAME}</span>
              </div>
          </div>
      <!-- END plShipOrder -->
    </div>

    <div id="mb_spaces_depots_ctnr">
      <!-- BEGIN mainBoardSpace -->
          <div id="mbSpaceBg_{SPACE_ID}" class="mbSpaceBg {COLOR}" style="left: {LEFT}%; top: {TOP}%;">
              <div id="space_mainboard_{SPACE_ID}" class="cob_space {BLACKORNUMB}"></div>
          </div>
      <!-- END mainBoardSpace -->

      <!-- BEGIN goodsDepot -->
          <div id="goods_depot_{DEPOT}" class="goods_depot">
              <!-- BEGIN goodsZone -->
                  <div id="depot_zone_{DEPOT}_{NB}" class="depot_zone depot_zone_{NB}"></div>
              <!-- END goodsZone -->
              <div id="goods_depot_clickzone_{DEPOT}" class="goods_depot_clickzone"></div>
          </div>
          <div id="possMove_wrap_depot_{DEPOT}" class="possMove_wrap"></div>
      <!-- END goodsDepot -->
    </div>

    <div id="help_mboard_ctnr">
      <div id="help_mboard_title">{HELP}</div>
      <div id="help_mboard_button_prev" class="help_mboard_button"></div>
      <div id="help_mboard_button_next" class="help_mboard_button"></div>
      <div id="help_mboard">
        <div id="help_mboard_slide_0" class="help_mboard_slide cob_visible"></div>
        <div id="help_mboard_slide_1" class="help_mboard_slide">
          <div id="help_mboard_item_0" class="help_mboard_item"></div> <!-- help_mboard_items in slide 1 and 2 are only there to display tooltips on mouseover -->
          <div id="help_mboard_item_1" class="help_mboard_item"></div>
          <div id="help_mboard_item_2" class="help_mboard_item"></div>
          <div id="help_mboard_item_3" class="help_mboard_item"></div>
        </div>
        <div id="help_mboard_slide_2" class="help_mboard_slide">
          <div id="help_mboard_item_4" class="help_mboard_item"></div>
          <div id="help_mboard_item_5" class="help_mboard_item"></div>
          <div id="help_mboard_item_6" class="help_mboard_item"></div>
          <div id="help_mboard_item_7" class="help_mboard_item"></div>
        </div>
        <div id="help_mboard_slide_3" class="help_mboard_slide help_mboard_slide_colorblind">
          <div class="help_mboard_item">{BEIGE}</div>
          <div class="help_mboard_item">{YELLOW}</div>
          <div class="help_mboard_item">{DGREEN}</div>
        </div>
        <div id="help_mboard_slide_4" class="help_mboard_slide help_mboard_slide_colorblind">
          <div class="help_mboard_item">{GREY}</div>
          <div class="help_mboard_item">{BLUE}</div>
          <div class="help_mboard_item">{LGREEN}</div>
        </div>
      </div>
    </div>

    <div id="bonus_tiles_ctnr"></div>
    <div id="discarded_tiles"></div>
</div>

<!-- BEGIN playerBoard -->
  <div id="player_block_{PLAYER_ID}" class="whiteblock cob_player_block">
    <h3 style="color: #{PLAYER_COLOR};">{PLAYER_NAME}</h3>
    <div id="cob_player_board_{PLAYER_ID}" class="cob_player_board">
      <div class="plBoardCounters_ctnr">
        <div class="cob_counterLine">
          <div class="workers plBoardCounters"><div id="takeWorkers_button_{PLAYER_ID}" class="takeWorkers_button"></div></div>
          <span id="counter_workers_plBoard_{PLAYER_ID}" class="plBoardCounters"></span>
        </div>
        <div class="cob_counterLine">
          <div class="silverlings plBoardCounters"></div>
          <span id="counter_silverlings_plBoard_{PLAYER_ID}" class="plBoardCounters"></span>
        </div>
      </div>

      <div id="plBdNumber_{PLAYER_ID}" class="plBdNumber"></div>

      <div id="actionHelp_{PLAYER_ID}" class="cob_actionHelp ah_onBoard"></div>

      <div id="space_{PLAYER_ID}_storage_0" class="cob_space storage highlightNonObvious" style="left: 4.7%;"></div>
      <div id="space_{PLAYER_ID}_storage_1" class="cob_space storage highlightNonObvious" style="left: 19.7%;"></div>
      <div id="space_{PLAYER_ID}_storage_2" class="cob_space storage highlightNonObvious" style="left: 34.6%;"></div>

      <div class="goods_storage_ctnr">
        <div id="goods_possMoveItems_ctnr_{PLAYER_ID}" class="goods_possMoveItems_ctnr">
          <div id="possMove_wrap_gdsStorage_{PLAYER_ID}_0" class="possMove_wrap possMove_wrap_gdsStorage_0"></div>
          <div id="possMove_wrap_gdsStorage_{PLAYER_ID}_1" class="possMove_wrap possMove_wrap_gdsStorage_1"></div>
          <div id="possMove_wrap_gdsStorage_{PLAYER_ID}_2" class="possMove_wrap possMove_wrap_gdsStorage_2"></div>
        </div>
        <div id="goods_storage_{PLAYER_ID}_2" class="goods_storage goods_storage_3">
          <div id="goods_possMoveBorder_{PLAYER_ID}_2" class="goods_possMoveBorder border3"></div>
        </div>
        <div id="goods_storage_{PLAYER_ID}_1" class="goods_storage goods_storage_2">
          <div id="goods_possMoveBorder_{PLAYER_ID}_1" class="goods_possMoveBorder border3"></div>
        </div>
        <div id="goods_storage_{PLAYER_ID}_0" class="goods_storage goods_storage_1">
          <div id="goods_possMoveBorder_{PLAYER_ID}_0" class="goods_possMoveBorder border3"></div>
        </div>
        <div id="goods_sold_{PLAYER_ID}" class="goods_sold"></div>
        <div id="goods_sold_number_{PLAYER_ID}" class="goods_sold_number">0</div>
      </div>

      <div id="estate_{PLAYER_ID}" class="estate">
        <div id="estBg_{PLAYER_ID}" class="estBg"></div>
        <div class="estSpBorders"></div>
        <div id="estSpaces_{PLAYER_ID}" class="estSpaces highlightNonObvious">
          <!-- BEGIN playerSpace -->
          <div id="space_{PLAYER_ID}_estate_{SPACE_ID}" class="cob_space border3" style="left: {LEFT}%; top: {TOP}%;">
              <div id="possMove_wrap_space_{SPACE_ID}" class="possMove_wrap"></div>
              <div id="space_clickzone_{PLAYER_ID}_{SPACE_ID}" class="clickzone"></div>
          </div>
          <!-- END playerSpace -->
        </div>
      </div>

      <div id="die_{PLAYER_ID}_1" class="cob_die die_real die1 cob_available"></div>
      <div id="die_{PLAYER_ID}_2" class="cob_die die_real die2 cob_available"></div>

    </div>
  </div>
<!-- END playerBoard -->

<div id="help_noTooltip_wrap" class="whiteblock">
  <h2 id="help_noTooltip_title" class="cob_closed additionalSection_title"> {TILE_HELP_SECTION}</h2>
  <div id="help_noTooltip" class="additionalSection">
    <p>{TILE_HELP_CLICK_TO_DISPLAY}</p>
    <div id="help_noTooltip_selector" >
      <div id="help_noTooltip_selector_allButYellowTiles" ></div>
      <div id="help_noTooltip_selector_yellowTiles" ></div>
    </div>
    <div id="help_noTooltip_text" >
    </div>
  </div>
</div>

<div id="discardedTiles_display_wrap" class="whiteblock">
  <h2 id="discardedTiles_display_title" class="cob_closed additionalSection_title"> {DISCARDED_TILES_SECTION}</h2>
  <div id="discardedTiles_display" class="additionalSection">
    <div>
      <h6>{PHASE A}</h6>
      <div id="discarded_phase1"></div>
    </div>
    <div>
      <h6>{PHASE B}</h6>
      <div id="discarded_phase2"></div>
    </div>
    <div>
      <h6>{PHASE C}</h6>
      <div id="discarded_phase3"></div>
    </div>
    <div>
      <h6>{PHASE D}</h6>
      <div id="discarded_phase4"></div>
    </div>
  </div>
</div>

<script type="text/javascript">

// Javascript HTML templates

var jstpl_plPanelItem =
      '<div class="plPanelItem">'+
          '<div id="counter_icon_${type}_${plId}" class="plPanelIcon ${type}"></div>'+
          '<span id="counter_${type}_plPanel_${plId}" class="plPanelSpan"></span>'+
      '</div>';
var jstpl_plPanelSettingsButton =
  '<div id="plPanelSettings_ctnr">'+
    '<span id="plPanelSettings_button">&#xf013;</span>'+
  '</div>';
var jstpl_plPanelSettingsContent =
  '<div id="plPanelSettings_content">'+
    '<div id="zoomLevelWrap" class="plPanelOneSetting_wrap">'+
      '<span id="zoomLevelLabel"></span> <span id="cob_zoomButton_down" class="cob_zoomButton">-</span> '+
      '<span id="zoomLevelValue"></span> <span id="cob_zoomButton_up" class="cob_zoomButton">+</span>'+
    '</div>'+
  '</div>';

var jstpl_plPanPref = '<hr><div id="plPanPref_${prefId}_wrap" class="plPanelOneSetting_wrap">'+
        '<span id="plPanPref_${prefId}_label"></span>'+
        '<div id="plPanPref_${prefId}_choices"></div>'+
      '</div>';

var jstpl_prefChoice = '<div><input type="radio" id="cob_${inpValue}" name="${inpName}" value="${inpValue}" ${checked} />'+
          ' <label for="cob_${inpValue}">${label}</label></div>';

var jstpl_estSpaceBg = '<div id="estSpaceBg_${plId}_${spaceId}" class="estSpaceBg ${spaceType}" '+
          'style="left: ${left}%; top: ${top}%;"></div>';
var jstpl_estSpaceBg_die = '<div class="estSpaceBg_die dieValue_${dieNb}"></div>';

var jstpl_goods = '<div id="goods_${id}" class="goods goods_real type_${type}">'+
                    '<div id="possMove_wrap_goods_${id}" class="possMove_wrap"></div>'+
                  '</div>';
var jstpl_goods_choice = '<div id="goods_choice_${type}" class="goods goods_choice border3 type_${type}"></div> x${nb}';

var jstpl_tile = '<div id="tile_${id}" class="tile tile_real border3" style="background-position:${x}% ${y}%;">'+
                    '<div id="possMove_wrap_tile_${id}" class="possMove_wrap"></div>'+
                    '<div class="clickzone" id="tile_clickzone_${id}"></div>'+
                '</div>';
var jstpl_possMoveItem = '<div class="possMove_item ${type}"></div>';

var jstpl_disc = '<div id="ordertrack_disc_${plId}" class="cob_disc c_${color}"></div>';
var jstpl_bonusTile = '<div id="bonTile_${id}" class="bonus_tile bonTile_${size}"></div>';

var jstpl_die_log = '<div title="(die ${value})" class="cob_die cob_log_image" style="background-position:${x}% ${y}%;"></div>';
var jstpl_tile_log = '<div title="(tile ${name})" class="tile cob_log_image" style="background-position:${x}% ${y}%;"></div>';
var jstpl_goods_log = '<div title="(goods ${type})" class="goods cob_log_image type_${type}"></div>';
var jstpl_workers_log = '<div title="(worker)" class="workers cob_log_image"></div>';
var jstpl_silverlings_log = '<div title="(silver coin)" class="silverlings cob_log_image"></div>';

var jstpl_tile_noTooltipSelector = '<div id="tile_noTooltip_${spritePos}" class="tile" style="background-position:${x}% ${y}%;"></div>';
var jstpl_tileTtip = '<div class="cob_ttipCell"><div class="tile tile_tooltip" style="background-position:${x}% ${y}%;"></div></div>';
jstpl_tileTtip += '<div class="cob_ttipCell">';
jstpl_tileTtip += '<div class="tooltiptext cob_ttipHeader">${tileName}</div>';
jstpl_tileTtip += '<div class="tooltiptext">${tTipDescr}</div>';
jstpl_tileTtip += '</div>';
</script>  

{OVERALL_GAME_FOOTER}
